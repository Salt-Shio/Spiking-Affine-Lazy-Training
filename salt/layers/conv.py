"""conv 層：設定 ConvConfig、接上輸入形狀的 ConvLayer、建佇列。

建佇列：每個輸出位置 (y, x) 一列，收感受野內的輸入事件，照事件順序排；這個位置的各個輸出 channel 共用
這一列，只差權重。每一欄記 Δt（跟前一欄的時間差，第一欄跟 0 比）、權重位置（kernel 的
(輸入 channel, ky, kx) 攤平：輸入 channel × k × k + ky × k + kx）、事件編號。
真事件之後補一欄，把 V 衰減到整串輸入最後一筆真事件的時間；這欄只衰減、不加權重。
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from salt.checks import check_int
from salt.events import EventStream, InputEvents
from salt.layers.layer import check_common_settings, sample_event_arrays
from salt.scan.scan_queue import ScanQueue


@dataclass(frozen=True, kw_only=True)
class ConvConfig:
    """conv 層的設定。除了 name，每個欄位都要寫；不 fire 的層不寫 v_th、alpha。建立時檢查每個欄位。"""
    channels: int               # 輸出 channel 數
    kernel: int                 # kernel 邊長（正方形）
    stride: int
    padding: int                # 四邊各補幾格
    tau: float                  # 衰減的時間常數，≥ 1
    fires: bool                 # 會不會 fire
    v_th: float | None = None   # 門檻，> 0；不 fire 的層不寫
    alpha: float | None = None  # 替代梯度的銳度，> 0；不 fire 的層不寫
    init_k: float               # 初始權重的尺度，> 0
    name: str | None = None     # 沒寫時由網路照順序取 conv1、conv2…

    def __post_init__(self):
        check_int("channels", self.channels, 1)
        check_int("kernel", self.kernel, 1)
        check_int("stride", self.stride, 1)
        check_int("padding", self.padding, 0)
        check_common_settings(self)

    def build(self, input_shape: tuple[int, ...]) -> "ConvLayer":
        """接在輸出形狀 input_shape = (channel, 高, 寬) 後面的 ConvLayer。接不上時 raise ValueError。"""
        return ConvLayer(config=self, input_shape=input_shape)


@dataclass(frozen=True)
class ConvLayer:
    """conv 層：設定加上輸入形狀 (channel, 高, 寬)。輸出高寬 = (輸入高寬 + 2 × padding − kernel) ÷ stride + 1（取整數）。"""
    config: ConvConfig
    input_shape: tuple[int, int, int]

    def __post_init__(self):
        if not isinstance(self.config, ConvConfig):
            raise TypeError(f"config 要是 ConvConfig，拿到 {type(self.config).__name__}")
        object.__setattr__(self, "input_shape", tuple(self.input_shape))
        if len(self.input_shape) != 3:
            raise ValueError(f"conv 的輸入要是 (channel, 高, 寬)，前一層的輸出是 {self.input_shape}")
        for dim in self.input_shape:
            check_int("輸入形狀的每一維", dim, 1)
        _, h_out, w_out = self.output_shape
        if h_out < 1 or w_out < 1:
            cfg = self.config
            raise ValueError(f"輸入 {self.input_shape[1]}×{self.input_shape[2]} 配 kernel {cfg.kernel}、"
                             f"stride {cfg.stride}、padding {cfg.padding}，輸出 {h_out}×{w_out} 沒有位置")

    @property
    def output_shape(self) -> tuple[int, int, int]:
        """(輸出 channel 數, 輸出高, 輸出寬)。"""
        cfg = self.config
        _, h_in, w_in = self.input_shape
        return (cfg.channels, (h_in + 2 * cfg.padding - cfg.kernel) // cfg.stride + 1,
                (w_in + 2 * cfg.padding - cfg.kernel) // cfg.stride + 1)

    @property
    def weight_shape(self) -> tuple[int, int]:
        """(輸出 channel 數, 輸入 channel 數 × kernel × kernel)。"""
        return (self.config.channels, self.input_shape[0] * self.config.kernel ** 2)

    def build_queue(self, events: InputEvents | EventStream, queue_columns: int | None
                    ) -> tuple[ScanQueue, jax.Array]:
        """一筆樣本的輸入事件排成表，回傳 (表, 佇列要幾欄)。

        events: 一筆樣本的輸入事件或事件流，來源編號是輸入形狀照列優先攤平。
        queue_columns: 佇列容量（每列幾欄），≥ 1。放不下的事件丟掉，表的 n_real 照實回報。
        佇列要幾欄 = 最擠的位置的真事件數 + 1（補的那欄），int32 純量；超過 queue_columns 時這張表被截掉了。
        queue_columns 不合時 raise ValueError、TypeError。
        """
        if queue_columns is None:
            raise ValueError("conv 層要給佇列容量 queue_columns")
        check_int("queue_columns", queue_columns, 1)
        times, sources, n_real_events = sample_event_arrays(events)

        rows, event_ids, positions = self._candidates(sources, n_real_events)
        n_rows = self.output_shape[1] * self.output_shape[2]
        event_index, weight_index, n_real = _pack_rows(rows, event_ids, positions, n_rows, queue_columns)
        delta_t = _delta_t(times, n_real_events, event_index, n_real)
        queue = ScanQueue(delta_t=delta_t, weight_index=weight_index, event_index=event_index, n_real=n_real)
        return queue, jnp.max(n_real) + 1

    def _candidates(self, sources: jax.Array, n_real_events: jax.Array
                    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """每筆事件會進哪些輸出位置的列，攤平成一串候選。

        回傳 (列, 事件編號, 權重位置)，長度都是 事件數 × N × N（N = ⌈kernel ÷ stride⌉，一軸最多幾個輸出位置）。
        不在感受野裡、或是空位事件的候選，列標成 輸出位置數（之後丟掉）。
        """
        cfg = self.config
        _, h_in, w_in = self.input_shape
        _, h_out, w_out = self.output_shape
        channel = sources // (h_in * w_in)
        y = sources // w_in % h_in
        x = sources % w_in
        out_y, valid_y, kernel_y = _axis_candidates(y, cfg.kernel, cfg.stride, cfg.padding, h_out)
        out_x, valid_x, kernel_x = _axis_candidates(x, cfg.kernel, cfg.stride, cfg.padding, w_out)
        length = sources.shape[0]
        is_real = jnp.arange(length) < n_real_events
        valid = valid_y[:, :, None] & valid_x[:, None, :] & is_real[:, None, None]
        rows = jnp.where(valid, out_y[:, :, None] * w_out + out_x[:, None, :], h_out * w_out)
        positions = (channel[:, None, None] * cfg.kernel ** 2 + kernel_y[:, :, None] * cfg.kernel
                     + kernel_x[:, None, :])
        event_ids = jnp.broadcast_to(jnp.arange(length, dtype=jnp.int32)[:, None, None], valid.shape)
        return rows.reshape(-1), event_ids.reshape(-1), positions.reshape(-1)


def _axis_candidates(coord: jax.Array, kernel: int, stride: int, padding: int, n_out: int
                     ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """一軸（y 或 x）上，每筆事件的座標落在哪幾個輸出位置的感受野裡、在 kernel 的第幾格。

    輸出位置 o 的感受野是輸入 o × stride − padding ~ o × stride − padding + kernel − 1，
    所以座標 i 落在 ⌈(i + padding − kernel + 1) ÷ stride⌉ ≤ o ≤ ⌊(i + padding) ÷ stride⌋，kernel 的第 i − o × stride + padding 格。
    回傳 (輸出位置, 合不合法, kernel 的第幾格)，形狀都是 (事件數, N)，N = ⌈kernel ÷ stride⌉。
    """
    n_candidates = (kernel - 1) // stride + 1
    first = -((kernel - 1 - coord - padding) // stride)   # ⌈(i + padding − kernel + 1) ÷ stride⌉
    last = (coord + padding) // stride
    out = first[:, None] + jnp.arange(n_candidates, dtype=jnp.int32)[None, :]
    valid = (out <= last[:, None]) & (out >= 0) & (out < n_out)
    return out, valid, coord[:, None] - out * stride + padding


def _pack_rows(rows: jax.Array, event_ids: jax.Array, positions: jax.Array, n_rows: int, queue_columns: int
               ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """候選照列分組、組內照事件順序，排成每列 queue_columns 欄。

    回傳 (事件編號, 權重位置, 每列真事件數)，前兩個是 (n_rows, queue_columns)，空欄是 0；
    每列真事件數是落在這列的候選數，可能超過 queue_columns（放不下的丟掉）。
    """
    # 候選本來就照事件順序排，穩定排序照列分組後，組內仍是事件順序
    order = jnp.argsort(rows, stable=True)
    rows, event_ids, positions = rows[order], event_ids[order], positions[order]
    index = jnp.arange(rows.shape[0])
    is_first = jnp.concatenate([jnp.ones(1, dtype=bool), rows[1:] != rows[:-1]])
    rank = index - jax.lax.cummax(jnp.where(is_first, index, 0))   # 在這列的第幾欄

    # 不要的候選（不在任何列、或放不下）寫到多開的一列、一欄再切掉
    kept = (rows < n_rows) & (rank < queue_columns)
    target_row = jnp.where(kept, rows, n_rows)
    target_column = jnp.where(kept, rank, queue_columns)
    empty = jnp.zeros((n_rows + 1, queue_columns + 1), dtype=jnp.int32)
    event_index = empty.at[target_row, target_column].set(event_ids)[:n_rows, :queue_columns]
    weight_index = empty.at[target_row, target_column].set(positions)[:n_rows, :queue_columns]
    n_real = jnp.zeros(n_rows + 1, dtype=jnp.int32).at[rows].add(1)[:n_rows]
    return event_index, weight_index, n_real


def _delta_t(times: jax.Array, n_real_events: jax.Array, event_index: jax.Array, n_real: jax.Array) -> jax.Array:
    """每一欄的 Δt，(列數, 欄數) int32。

    真事件的欄：跟前一欄的時間差，第一欄跟 0 比。
    真事件之後的第一欄：整串輸入最後一筆真事件的時間 − 這列最後一筆的時間（這列沒有事件時跟 0 比）。
    其餘的欄：0。
    """
    n_rows, n_columns = event_index.shape
    column = jnp.arange(n_columns)[None, :]
    is_real = column < n_real[:, None]
    column_times = jnp.where(is_real, times[event_index], 0)
    previous = jnp.concatenate([jnp.zeros((n_rows, 1), dtype=jnp.int32), column_times[:, :-1]], axis=1)
    last_input_time = jnp.where(n_real_events > 0, times[jnp.maximum(n_real_events - 1, 0)], 0)
    # 這列沒有事件時取到第 0 欄，它不是真事件、是 0
    last_row_time = jnp.take_along_axis(column_times, jnp.clip(n_real - 1, 0, n_columns - 1)[:, None], axis=1)[:, 0]
    after_real = jnp.where(column == n_real[:, None], (last_input_time - last_row_time)[:, None], 0)
    return jnp.where(is_real, column_times - previous, after_real).astype(jnp.int32)

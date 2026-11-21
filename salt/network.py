"""網路：輸入形狀、一列層設定、解碼方式。一批樣本從輸入事件開始一層一層往下跑，最後解碼成每個類別一個分數。

建網路時每一層接上前一層的輸出形狀變成完整的層，接不上就報錯；沒寫名字的層照種類跟順序取名；不 fire 的層
沒有輸出事件流，只能是最後一層；最後檢查解碼方式跟最後一層配不配。網路是 frozen dataclass、沒有陣列，
可以當 jit 的固定參數。
權重（浮點版）或量化參數（整數版）、容量、chunk_size 在 forward 時另外傳，都是「層名 → 值」的 dict。
JAX 攤開 dict 時照 key 排序，跑完交出的 dict 順序不一定是層的順序；要照層的順序走用 network.names。
"""
import unicodedata
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, fields

import jax
import jax.numpy as jnp

from salt.checks import check_int
from salt.decoders import DECODER_TYPES, Decoder
from salt.events import EventStream, InputEvents
from salt.layers import forward as layer_forward
from salt.layers.forward import LayerOutput
from salt.layers.layer import Layer, LayerConfig
from salt.layers.layer import init_weights as init_layer_weights
from salt.layers.layer_types import LAYER_TYPES
from salt.quant_params import QuantParams

_LAYER_TYPE_NAMES = {config_type: type_name for type_name, config_type in LAYER_TYPES.items()}
_DECODER_TYPE_NAMES = {decoder_type: type_name for type_name, decoder_type in DECODER_TYPES.items()}


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class LayerCapacity:
    """一層的容量，欄位跟需求量 LayerDemand 同名、同單位。由跑資料記著，forward 時傳進來。

    每層一律三項，用不到的那一項不讀：
    - queue_columns：fc 不讀，佇列長度就是輸入事件流的長度。
    - out_spikes：不 fire 的層不讀，它不抽輸出。
    - extra_steps：不 fire 的層不讀（不會提早結束），整數版也不讀（一欄一步）。
    建立時檢查每個欄位的型別跟範圍，用到容量的程式不再各自檢查。下限 1、1、0 就是各項最小的合法值：
    conv 每列至少有補的那一欄、事件流至少 1 格、不 fire 或 chunk_size 1 時不用多掃。
    三欄都是 jit 的固定參數（static）：容量決定陣列多大，「層名 → LayerCapacity」的 dict 直接當一般參數
    傳進編譯過的函式，同一組容量沿用同一份編譯結果，換一組就重新編譯。
    """
    queue_columns: int = field(metadata=dict(static=True))   # 佇列容量（每列幾欄），≥ 1
    out_spikes: int = field(metadata=dict(static=True))      # 輸出 spike 數的容量，≥ 1
    extra_steps: int = field(metadata=dict(static=True))     # 多掃次數，≥ 0

    def __post_init__(self):
        check_int("queue_columns", self.queue_columns, 1)
        check_int("out_spikes", self.out_spikes, 1)
        check_int("extra_steps", self.extra_steps, 0)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class NetworkOutput:
    """一批樣本跑完網路交出的東西，每個陣列最前面多一個筆數的維度。"""
    layers: dict[str, LayerOutput]  # 層名 → 這層的輸出事件流、掃描結果、需求量、記軌跡時每一步的時間
    scores: jax.Array               # (筆數, 類別數) float32，解碼交出的分數；整數版已換回物理尺度


@dataclass(frozen=True)
class Network:
    """網路。建立時接起每一層、取名、檢查解碼方式。

    input_shape: 網路的輸入形狀，例如 (2, 34, 34)；輸入事件的來源編號是它照列優先攤平。
    layer_configs: 一列層設定，例如 ConvConfig、FCConfig，型別要在 LAYER_TYPES 裡。
    decoder: 解碼方式，例如 MembraneRegression()，型別要在 DECODER_TYPES 裡。
    型別不對 raise TypeError；形狀接不上、名字重複、不 fire 的層後面還有層、解碼方式跟最後一層不配時
    raise ValueError，出錯的是某一層時錯誤附上層名。
    """
    input_shape: tuple[int, ...]
    layer_configs: tuple[LayerConfig, ...]
    decoder: Decoder
    layers: tuple[Layer, ...] = field(init=False, compare=False, repr=False)  # 接上輸入形狀的完整的層
    names: tuple[str, ...] = field(init=False, compare=False, repr=False)     # 每層的名字，跟 layers 對齊

    def __post_init__(self):
        object.__setattr__(self, "input_shape", tuple(self.input_shape))
        object.__setattr__(self, "layer_configs", tuple(self.layer_configs))
        if not self.input_shape:
            raise ValueError("input_shape 至少要一維")
        for dim in self.input_shape:
            check_int("input_shape 的每一維", dim, 1)
        if not self.layer_configs:
            raise ValueError("layer_configs 至少要一層")

        names = _layer_names(self.layer_configs)
        layers = []
        shape = self.input_shape
        for i, (name, config) in enumerate(zip(names, self.layer_configs)):
            with _about_layer(name):
                layer = config.build(shape)
                if not config.fires and i < len(names) - 1:
                    raise ValueError(f"不 fire 的層沒有輸出事件流，只能是最後一層；後面還接了 {names[i + 1]}")
            layers.append(layer)
            shape = layer.output_shape

        if type(self.decoder) not in _DECODER_TYPE_NAMES:
            raise TypeError(f"decoder 要是 {[t.__name__ for t in DECODER_TYPES.values()]} 其中一種（DECODER_TYPES），"
                            f"拿到 {type(self.decoder).__name__}")
        self.decoder.check(layers[-1], names[-1])
        object.__setattr__(self, "layers", tuple(layers))
        object.__setattr__(self, "names", names)

    @property
    def n_classes(self) -> int:
        """類別數：膜電位回歸、頻率是最後一層的神經元數，群體是神經元數 ÷ 每組幾顆。"""
        return self.decoder.n_classes(self.layers[-1])

    def summary(self) -> str:
        """每層輸入、輸出形狀的表，加上解碼方式跟類別數。給入口印進 log、notebook 印出來看。例：

            層     種類  輸入     輸出
            conv1  conv  2×34×34  8×17×17
            conv2  conv  8×17×17  16×9×9
            out    fc    16×9×9   10
            解碼：membrane_regression，10 類
        """
        rows = [("層", "種類", "輸入", "輸出")]
        for name, layer in zip(self.names, self.layers):
            rows.append((name, _LAYER_TYPE_NAMES[type(layer.config)], _shape_text(layer.input_shape),
                         _shape_text(layer.output_shape)))
        widths = [max(_display_width(row[i]) for row in rows) for i in range(len(rows[0]))]
        lines = ["  ".join(_pad(cell, width) for cell, width in zip(row, widths)).rstrip() for row in rows]
        decoder_fields = "、".join(f"{f.name} {getattr(self.decoder, f.name)}" for f in fields(self.decoder))
        decoder_text = _DECODER_TYPE_NAMES[type(self.decoder)] + (f"（{decoder_fields}）" if decoder_fields else "")
        lines.append(f"解碼：{decoder_text}，{self.n_classes} 類")
        return "\n".join(lines)

    def init_weights(self, key: jax.Array) -> dict[str, jax.Array]:
        """每層的初始權重，層名 → (channel 數, 權重位置數) float32。key 分成每層一把。"""
        keys = jax.random.split(key, len(self.layers))
        return {name: init_layer_weights(layer, layer_key)
                for name, layer, layer_key in zip(self.names, self.layers, keys)}

    def float_forward(self, weights: Mapping[str, jax.Array], events: InputEvents, *,
                      capacities: Mapping[str, LayerCapacity], chunk_sizes: Mapping[str, int] | None,
                      trace: bool = False) -> NetworkOutput:
        """浮點版：一批樣本跑過每一層，最後解碼。所有樣本共用同一份權重。

        weights: 層名 → 浮點權重表 (channel 數, 權重位置數)。
        events: 一批輸入事件，時間、來源編號是 (筆數, 長度)；只跑一筆就給筆數 1 的一批。
        capacities: 層名 → 這層的容量（每層一律三項，用不到的不讀，見 LayerCapacity）。
        chunk_sizes: 層名 → 一步最多拿幾欄，≥ 1。記軌跡時可以給 None，一律 1；給了不是 1 的值報錯。
        trace: True 時每層多交每一步的 V、時間、是不是真事件。
        交給解碼的是最後一層每顆神經元最後的 V、每一步強度加總的總和。
        層名對不上、輸入不是一批時 raise ValueError；權重形狀不合時由那一層報錯，錯誤附上層名。
        """
        self._check_layer_keys("weights", weights)
        self._check_capacities(capacities)
        chunk_sizes = self._chunk_sizes(chunk_sizes, trace)
        _check_batch(events)

        def one_sample(weights, sample):
            def run_layer(name, layer, stream):
                capacity = capacities[name]
                return layer_forward.float_forward(
                    layer, weights[name], stream, queue_columns=capacity.queue_columns,
                    out_spikes=capacity.out_spikes, extra_steps=capacity.extra_steps,
                    chunk_size=chunk_sizes[name], trace=trace)

            outputs = self._run_layers(sample, run_layer)
            last = outputs[self.names[-1]].result
            scores = self.decoder.scores(last.v_final, jnp.sum(last.step_strength, axis=-1))
            return NetworkOutput(layers=outputs, scores=scores)

        return jax.vmap(one_sample, in_axes=(None, 0))(dict(weights), events)

    def int_forward(self, params: Mapping[str, QuantParams], events: InputEvents, *,
                    capacities: Mapping[str, LayerCapacity], trace: bool = False) -> NetworkOutput:
        """整數版：一批樣本照 FPGA 的暫存器跑過每一層，最後解碼。所有樣本共用同一份量化參數。

        params: 層名 → 這層的量化參數。
        events、capacities: 同 float_forward；整數版一欄一步，不讀容量的 extra_steps。
        trace: True 時每層多交每一步寫回之後的值、時間、是不是真事件。
        每層的掃描結果是暫存器值。交給解碼的最後的 V 先換回物理尺度：暫存器值 × 2^(−f_V) × 這顆神經元所在
        channel 的縮放倍率；每顆的縮放倍率可能不同，直接比暫存器會選錯類別。強度總和是 fire 次數。
        錯誤同 float_forward。
        """
        self._check_layer_keys("params", params)
        self._check_capacities(capacities)
        _check_batch(events)

        def one_sample(params, sample):
            def run_layer(name, layer, stream):
                capacity = capacities[name]
                return layer_forward.int_forward(layer, params[name], stream, queue_columns=capacity.queue_columns,
                                                 out_spikes=capacity.out_spikes, trace=trace)

            outputs = self._run_layers(sample, run_layer)
            last_name = self.names[-1]
            last = outputs[last_name].result
            v_final = _physical_v(last.v_final, params[last_name])
            fire_counts = jnp.sum(last.fired, axis=-1, dtype=jnp.float32)
            return NetworkOutput(layers=outputs, scores=self.decoder.scores(v_final, fire_counts))

        return jax.vmap(one_sample, in_axes=(None, 0))(dict(params), events)

    def _run_layers(self, sample: InputEvents,
                    run_layer: Callable[[str, Layer, InputEvents | EventStream], LayerOutput]
                    ) -> dict[str, LayerOutput]:
        """一筆樣本一層一層往下跑，每層的輸出事件流餵給下一層。run_layer(層名, 層, 輸入) 跑一層。"""
        outputs = {}
        stream = sample
        for name, layer in zip(self.names, self.layers):
            with _about_layer(name):
                outputs[name] = run_layer(name, layer, stream)
            stream = outputs[name].out_events
        return outputs

    def _check_layer_keys(self, what: str, values) -> None:
        """values 要是 dict，key 剛好是每層的名字。不是 dict 時 raise TypeError，少了或多了層名時 raise ValueError。"""
        if not isinstance(values, Mapping):
            raise TypeError(f"{what} 要是「層名 → 值」的 dict，拿到 {type(values).__name__}")
        missing = [name for name in self.names if name not in values]
        extra = [key for key in values if key not in self.names]
        if missing or extra:
            raise ValueError(f"{what} 的層名要剛好是 {list(self.names)}，少了 {missing}、多了 {extra}")

    def _check_capacities(self, capacities) -> None:
        """capacities 的層名要對得上，每個值要是 LayerCapacity。"""
        self._check_layer_keys("capacities", capacities)
        for name in self.names:
            if not isinstance(capacities[name], LayerCapacity):
                raise TypeError(f"capacities[{name!r}] 要是 LayerCapacity，拿到 {type(capacities[name]).__name__}")

    def _chunk_sizes(self, chunk_sizes, trace: bool) -> Mapping[str, int]:
        """檢查 chunk_sizes，回傳每層要用的值。記軌跡時可以給 None，一律 1。"""
        if chunk_sizes is None:
            if not trace:
                raise ValueError("浮點版要給 chunk_sizes（層名 → 一步最多拿幾欄）；只有記軌跡時可以不給，一律 1")
            return {name: 1 for name in self.names}
        self._check_layer_keys("chunk_sizes", chunk_sizes)
        for name in self.names:
            check_int(f"chunk_sizes[{name!r}]", chunk_sizes[name], 1)
        return chunk_sizes


def hashable_chunk_sizes(chunk_sizes: Mapping[str, int] | None) -> tuple[tuple[str, int], ...] | None:
    """chunk_sizes 換成能當 jit 固定參數的 (層名, 值) tuple，None 照樣是 None：固定參數要能 hash，dict 不行。

    chunk_sizes 決定掃描的步數，編譯 float_forward 的人（整批跑、訓練包裝）要把它當固定參數；
    編譯過的函式裡用 dict() 轉回來交給 float_forward。值跟層名對不對由 float_forward 檢查。
    不是 dict 也不是 None 時 raise TypeError。
    """
    if chunk_sizes is None:
        return None
    if not isinstance(chunk_sizes, Mapping):
        raise TypeError(f"chunk_sizes 要是「層名 → 值」的 dict，拿到 {type(chunk_sizes).__name__}")
    return tuple(chunk_sizes.items())


def _layer_names(configs: tuple[LayerConfig, ...]) -> tuple[str, ...]:
    """每層的名字：有寫 name 就用它，沒寫用種類名加上它是這個種類的第幾層，例如 conv1、conv2、fc1。

    層設定的型別不在 LAYER_TYPES 時 raise TypeError；名字重複時 raise ValueError：
    名字是權重、量化規格、chunk_size 照層查的 key。
    """
    counts: dict[str, int] = {}
    names = []
    for i, config in enumerate(configs):
        type_name = _LAYER_TYPE_NAMES.get(type(config))
        if type_name is None:
            raise TypeError(f"第 {i + 1} 層的設定要是 {[t.__name__ for t in LAYER_TYPES.values()]} 其中一種"
                            f"（LAYER_TYPES），拿到 {type(config).__name__}")
        counts[type_name] = counts.get(type_name, 0) + 1
        names.append(config.name if config.name is not None else f"{type_name}{counts[type_name]}")
    duplicated = sorted({name for name in names if names.count(name) > 1})
    if duplicated:
        raise ValueError(f"層的名字 {duplicated} 重複（每層依序是 {names}）；名字是權重、量化規格、chunk_size 照層查的 key")
    return tuple(names)


def _check_batch(events) -> None:
    """events 要是一批輸入事件：不是 InputEvents 時 raise TypeError，時間不是 (筆數, 長度) 時 raise ValueError。"""
    if not isinstance(events, InputEvents):
        raise TypeError(f"events 要是 InputEvents，拿到 {type(events).__name__}")
    if events.times.ndim != 2:
        raise ValueError(f"一次跑一批：時間、來源編號要是 (筆數, 長度)，拿到形狀 {events.times.shape}；"
                         f"只跑一筆就給筆數 1 的一批")


def _physical_v(register_values: jax.Array, params: QuantParams) -> jax.Array:
    """(神經元數,) 的暫存器值換回物理尺度，float32：暫存器值 × 2^(−f_V) × 這顆神經元所在 channel 的縮放倍率。

    神經元編號 = channel × 列數 + 列，同一個 channel 的列連在一起，所以縮放倍率照 channel 各重複列數次。
    暫存器值的絕對值超過 2^24 時，轉 float32 會被捨入。
    """
    scales = jnp.asarray(params.scales, dtype=jnp.float32)
    n_rows = register_values.shape[-1] // scales.shape[0]
    return register_values.astype(jnp.float32) * jnp.float32(2.0 ** -params.spec.f_V) * jnp.repeat(scales, n_rows)


@contextmanager
def _about_layer(name: str):
    """這一層出錯時在錯誤附上層名再丟出：層、掃描的錯誤訊息只講欄位，看不出是網路的哪一層。"""
    try:
        yield
    except (TypeError, ValueError) as error:
        error.add_note(f"出錯的層：{name}")
        raise


def _shape_text(shape: tuple[int, ...]) -> str:
    """形狀寫成 8×17×17。"""
    return "×".join(str(dim) for dim in shape)


def _display_width(text: str) -> int:
    """在終端機上佔幾格：中文這類全形字佔 2 格。"""
    return sum(2 if unicodedata.east_asian_width(char) in ("W", "F") else 1 for char in text)


def _pad(text: str, width: int) -> str:
    """右邊補空白到佔 width 格。"""
    return text + " " * (width - _display_width(text))

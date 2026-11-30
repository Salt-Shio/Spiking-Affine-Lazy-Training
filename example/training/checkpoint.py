"""checkpoint：續練要的東西，每個 epoch 結束存一份、蓋掉舊的。

內容：權重、optimizer 狀態、完成到第幾個 epoch、best 是哪個 epoch 跟它的準確率、跑資料手上的容量。
best 的權重已經是模型檔、指標已經逐 epoch 寫進 csv，不放進來。打亂順序的 key 不存：第 k 個 epoch 的順序
由 seed 跟 k 算得出來。

檔案格式是 npz：meta 是一個 JSON 字串，放哪種檔、格式版本、完成的 epoch 數、best、容量；
權重一層一個陣列（weights/<層名>），optimizer 狀態攤平成一列陣列（opt_state/0、opt_state/1…）。
optimizer 狀態的結構不存：讀回時拿同一個 optimizer 對同樣形狀的權重 init 出的結構當樣板組回去，
個數、形狀、dtype 有一項不同就報錯。
這裡只管格式；放在哪、怎麼蓋掉舊的那份（先寫暫存檔再改名）由 TrainRun 決定。
"""
import json
import os
from dataclasses import dataclass, fields
from typing import IO, Any

import jax
import jax.numpy as jnp
import numpy as np

from salt.layers.forward import check_weight_shape
from salt.network import LayerCapacity, Network

_KIND = "train_checkpoint"
_VERSION = 1
_META_KEYS = ("kind", "version", "completed_epochs", "best_epoch", "best_val_accuracy", "capacities")


@dataclass(frozen=True, eq=False)
class Checkpoint:
    """epoch 結束時續練要的狀態。"""
    weights: dict[str, Any]                 # 層名 → 浮點權重 (channel 數, 權重位置數)
    opt_state: Any                          # optax 的 optimizer 狀態
    completed_epochs: int                   # 完成到第幾個 epoch（從 1 算），續練從下一個接
    best_epoch: int                         # val 準確率最高的 epoch
    best_val_accuracy: float                # 那個 epoch 的 val 準確率
    capacities: dict[str, LayerCapacity]    # 層名 → 跑資料手上的容量（縮小之後）


def save_checkpoint(file: str | os.PathLike | IO[bytes], checkpoint: Checkpoint) -> None:
    """checkpoint 寫進 file（路徑或打開的二進位檔）。"""
    if not isinstance(checkpoint, Checkpoint):
        raise TypeError(f"checkpoint 要是 Checkpoint，拿到 {type(checkpoint).__name__}")
    meta = {"kind": _KIND, "version": _VERSION, "completed_epochs": checkpoint.completed_epochs,
            "best_epoch": checkpoint.best_epoch, "best_val_accuracy": checkpoint.best_val_accuracy,
            "capacities": {name: {f.name: getattr(capacity, f.name) for f in fields(LayerCapacity)}
                           for name, capacity in checkpoint.capacities.items()}}
    arrays = {f"weights/{name}": np.asarray(weights) for name, weights in checkpoint.weights.items()}
    leaves = jax.tree_util.tree_leaves(checkpoint.opt_state)
    arrays.update({f"opt_state/{i}": np.asarray(leaf) for i, leaf in enumerate(leaves)})
    np.savez(file, meta=np.array(json.dumps(meta, ensure_ascii=False)), **arrays)


def read_completed_epochs(path: str | os.PathLike) -> int:
    """只讀 checkpoint 完成到第幾個 epoch，不組回權重跟 optimizer 狀態：續練開始前判斷跑完沒、
    要 final 卻沒有時說明當到哪裡。"""
    meta, _ = _read(path)
    return meta["completed_epochs"]


def load_checkpoint(path: str | os.PathLike, network: Network, opt_state_template: Any) -> Checkpoint:
    """讀 checkpoint，權重、optimizer 狀態轉成 jax 陣列。

    network: 這個 run 的網路，檢查權重的層名、形狀。
    opt_state_template: 同一個 optimizer 對同樣形狀的權重 init 出的狀態，只看結構、形狀、dtype，不看值；
        可以是 jax.eval_shape 交出的形狀樣板，不用真的 init。
    不是 checkpoint 檔、格式版本不認得時 raise ValueError；權重的層名、形狀對不上，optimizer 狀態的個數、
    形狀、dtype 跟樣板對不上時 raise ValueError（例如 config 換了 optimizer）。
    """
    meta, arrays = _read(path)
    weight_keys = [key for key in arrays if key.startswith("weights/")]
    weights = {key.removeprefix("weights/"): arrays[key] for key in weight_keys}
    network.check_layer_keys("checkpoint 的權重", weights)
    for name, layer in zip(network.names, network.layers):
        check_weight_shape(f"checkpoint 的權重 {name}", weights[name].shape, layer)

    template_leaves, treedef = jax.tree_util.tree_flatten(opt_state_template)
    n_saved = len(arrays) - len(weight_keys)
    if n_saved != len(template_leaves):
        raise ValueError(f"checkpoint 的 optimizer 狀態有 {n_saved} 個陣列，這個 optimizer 要 {len(template_leaves)} 個；"
                         f"optimizer 的結構對不上")
    leaves = []
    for i, template in enumerate(template_leaves):
        saved = arrays[f"opt_state/{i}"]
        if saved.shape != tuple(template.shape) or saved.dtype != template.dtype:
            raise ValueError(f"checkpoint 的 optimizer 狀態第 {i} 個陣列是 {saved.dtype}{list(saved.shape)}，"
                             f"這個 optimizer 要 {template.dtype}{list(template.shape)}；optimizer 的結構對不上")
        leaves.append(jnp.asarray(saved))

    capacities = meta["capacities"]
    network.check_layer_keys("checkpoint 的容量", capacities)
    return Checkpoint(weights={name: jnp.asarray(weights[name]) for name in network.names},
                      opt_state=jax.tree_util.tree_unflatten(treedef, leaves),
                      completed_epochs=meta["completed_epochs"], best_epoch=meta["best_epoch"],
                      best_val_accuracy=meta["best_val_accuracy"],
                      capacities={name: LayerCapacity(**capacities[name]) for name in network.names})


def _read(path: str | os.PathLike) -> tuple[dict, dict[str, np.ndarray]]:
    """讀 npz，查 meta 是 checkpoint、版本認得、欄位齊全，交回 (meta, 其餘陣列)。"""
    with np.load(path, allow_pickle=False) as data:
        contents = {key: data[key] for key in data.files}
    if "meta" not in contents:
        raise ValueError(f"{path} 不是 checkpoint 檔（沒有 meta）")
    meta = json.loads(str(contents.pop("meta")))
    if not isinstance(meta, dict) or meta.get("kind") != _KIND:
        raise ValueError(f"{path} 不是 checkpoint 檔（kind 是 {meta.get('kind') if isinstance(meta, dict) else meta!r}）；"
                         f"模型檔用 salt.saving.load_model 讀")
    if meta.get("version") != _VERSION:
        raise ValueError(f"{path} 的格式版本 {meta.get('version')!r} 不認得，這版程式讀的是 {_VERSION}")
    if sorted(meta) != sorted(_META_KEYS):
        raise ValueError(f"{path} 的 meta 欄位要是 {list(_META_KEYS)}，拿到 {list(meta)}")
    return meta, contents

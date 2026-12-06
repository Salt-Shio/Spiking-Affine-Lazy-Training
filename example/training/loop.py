"""epoch 迴圈：從頭或從 checkpoint 接著練到最後一個 epoch，每個 epoch 結束寫結果。

每個 epoch：照 seed 跟 epoch 算這個 epoch 的順序 → 切成批，每批交給 salt 的訓練包裝 → 用整批跑跑 val →
呼叫容量處理（讓它決定要不要縮小）→ 指標 csv 加一列 → 權重快照、best、final → 最後存 checkpoint。
- epoch 從 1 算：csv 的 epoch 欄、快照 epoch_001、log 的 41/60、checkpoint 完成的 epoch 數都是同一個數。
- 跑完 val 才呼叫容量處理：val 的需求也算進這個 epoch 的最大需求，縮小時已經把 val 算進去。
- checkpoint 最後存：它記「完成到第幾個 epoch」，是這個 epoch 做完了的記號，要等該寫的都寫完。
- 湊不滿一批的尾巴丟掉：每個 epoch 打亂後才丟，每次丟的不同。val 不打亂、不丟尾巴。
"""
import logging
import time
from functools import partial

import jax
import numpy as np

from example.dataset import Samples
from example.eval_metrics import accuracy, sample_losses
from example.training.checkpoint import Checkpoint
from example.training.monitor import dormant_frac, val_batch_stats
from example.training.step import FIRE_COUNTS, make_train_step
from example.training.train_config import TrainConfig, build_optimizer
from example.training.train_run import TrainRun
from salt.decoders import predict
from salt.run.batches import float_run_batches
from salt.run.capacity import CapacityHandler
from salt.run.training import run_train_step

logger = logging.getLogger(__name__)


def run_keys(seed: int) -> tuple[jax.Array, jax.Array]:
    """train 節的 seed 分成兩把 key：(初始權重用的, 打亂順序用的)。"""
    init_key, shuffle_key = jax.random.split(jax.random.key(seed))
    return init_key, shuffle_key


def epoch_order(seed: int, epoch: int, n_train: int) -> np.ndarray:
    """train 節的 seed 是 seed 時，第 epoch 個 epoch（從 1 算）train 的順序：第 b 批是第 b × batch_size 起的
    batch_size 筆，湊不滿一批的尾巴不用。用 fold_in(打亂的 key, epoch) 算，有 seed 跟 epoch 就算得出來，
    續練、notebook 都不用從頭推。"""
    _, shuffle_key = run_keys(seed)
    return np.asarray(jax.random.permutation(jax.random.fold_in(shuffle_key, epoch), n_train))


def train_epochs(run: TrainRun, cfg: TrainConfig, train: Samples, val: Samples, *, resume: bool) -> None:
    """跑訓練，結果寫進 run。

    resume: False 從頭練（seed 產生初始權重）；True 從 run 的 checkpoint 接著練：帶回權重、optimizer 狀態、
        best、容量，指標 csv 刪掉 checkpoint 之後多出來的列。跑完沒由入口在之前檢查。
    train、val: 照 cfg 的 data 節抽好的樣本，筆數要跟 data 節寫的一樣。
    """
    network = cfg.model
    settings = cfg.train
    n_train = len(train.labels)
    if n_train != cfg.data.train.n_samples or len(val.labels) != cfg.data.val.n_samples:
        raise ValueError(f"train、val 的筆數要是 data 節寫的 {cfg.data.train.n_samples}、{cfg.data.val.n_samples}，"
                         f"拿到 {n_train}、{len(val.labels)}")
    n_batches = cfg.batches_per_epoch
    optimizer, schedule = build_optimizer(settings.optimizer, cfg.total_steps)
    init_key, _ = run_keys(settings.seed)
    logger.info("train %d 筆、val %d 筆；每批 %d 筆，每個 epoch %d 批，丟掉 %d 筆",
                n_train, len(val.labels), settings.batch_size, n_batches, n_train - n_batches * settings.batch_size)

    if resume:
        opt_state_template = jax.eval_shape(optimizer.init, jax.eval_shape(network.init_weights, init_key))
        checkpoint = run.load_checkpoint(network, opt_state_template)
        run.drop_metrics_after(checkpoint.completed_epochs)
        weights, opt_state = checkpoint.weights, checkpoint.opt_state
        best_epoch, best_accuracy = checkpoint.best_epoch, checkpoint.best_val_accuracy
        handler = CapacityHandler(network, checkpoint.capacities)
        first_epoch = checkpoint.completed_epochs + 1
    else:
        weights = network.init_weights(init_key)
        opt_state = optimizer.init(weights)
        best_epoch, best_accuracy = None, -1.0
        handler = CapacityHandler(network)
        first_epoch = 1

    # 一個 run 建一次：訓練包裝、整批跑照函式物件留編譯結果，每個 epoch 傳同一個物件不重新編譯
    train_step = make_train_step(network, optimizer)
    val_compute = partial(val_batch_stats, network)
    train_on_device = jax.device_put(train)

    for epoch in range(first_epoch, settings.epochs + 1):
        started = time.perf_counter()
        order = epoch_order(settings.seed, epoch, n_train)
        batch_metrics = []
        for b in range(n_batches):
            indices = order[b * settings.batch_size:(b + 1) * settings.batch_size]
            batch = jax.tree.map(lambda array: array[indices], train_on_device)
            weights, opt_state, metrics = run_train_step(handler, train_step, weights, opt_state, batch,
                                                         chunk_sizes=settings.chunk_size)
            batch_metrics.append(metrics)
        train_values = epoch_train_values(jax.device_get(batch_metrics))
        val_parts = float_run_batches(handler, weights, val.events, batch_size=settings.batch_size,
                                      compute=val_compute, chunk_sizes=settings.chunk_size)
        val_values = epoch_val_values(val_parts, val.labels)
        handler.end_epoch()

        is_best = val_values["val_accuracy"] > best_accuracy   # 同分保留較早的
        if is_best:
            best_epoch, best_accuracy = epoch, val_values["val_accuracy"]
        seconds = time.perf_counter() - started
        lr = float(schedule(epoch * n_batches - 1))   # 這個 epoch 最後一步用的 lr
        run.append_metrics(metrics_row(epoch, seconds, lr, train_values, val_values, network.names))
        if epoch % cfg.record.weight_snapshot_every == 0:
            run.save_weights(epoch, network, weights, chunk_sizes=settings.chunk_size)
        if is_best:
            run.save_weights("best", network, weights, chunk_sizes=settings.chunk_size)
        if epoch == settings.epochs:
            run.save_weights("final", network, weights, chunk_sizes=settings.chunk_size)
        run.save_checkpoint(Checkpoint(weights=weights, opt_state=opt_state, completed_epochs=epoch,
                                       best_epoch=best_epoch, best_val_accuracy=best_accuracy,
                                       capacities=handler.capacities))
        logger.info("epoch %d/%d  loss %.4f  val_loss %.4f  val_accuracy %.4f%s  %.0fs", epoch, settings.epochs,
                    train_values["loss"], val_values["val_loss"], val_values["val_accuracy"],
                    "  best" if is_best else "", seconds)

    logger.info("結束：best 是 epoch %d，val_accuracy %.4f", best_epoch, best_accuracy)


def epoch_train_values(batch_metrics: list[dict]) -> dict[str, float]:
    """一個 epoch 各批 train step 交出的 metrics → 指標名 → 這個 epoch 的值。

    每個數取各批的平均（各批筆數相同，等於逐筆平均）。<層名>/fire_counts 取平均後換成 <層名>/dormant_frac
    （dormant 只看比值，取平均跟加總一樣）；其餘要是純量，不是時 raise ValueError：csv 一格放一個數。
    """
    values = {}
    for key in batch_metrics[0]:
        mean = np.mean([np.asarray(metrics[key]) for metrics in batch_metrics], axis=0)
        if key.endswith("/" + FIRE_COUNTS):
            values[key.removesuffix(FIRE_COUNTS) + "dormant_frac"] = dormant_frac(mean)
        elif mean.ndim != 0:
            raise ValueError(f"metrics 的 {key} 形狀是 {mean.shape}，不是純量；csv 一格放一個數，"
                             f"每顆神經元的 fire 次數要叫 <層名>/{FIRE_COUNTS}")
        else:
            values[key] = float(mean)
    return values


def epoch_val_values(val_parts: list[dict], labels) -> dict[str, float]:
    """整批跑交回的各批 val_batch_stats → val_accuracy、val_loss、<層名>/val_firing_rate、<層名>/val_dormant_frac。
    分數往下接、跟標籤比；firing rate 的和、fire 次數相加。"""
    scores = np.concatenate([part["scores"] for part in val_parts])
    labels = np.asarray(labels)
    n_samples = len(labels)
    values = {"val_accuracy": accuracy(np.asarray(predict(scores)), labels),
              "val_loss": float(np.mean(sample_losses(scores, labels)))}
    for name in val_parts[0]["firing_rate_sum"]:
        values[f"{name}/val_firing_rate"] = float(sum(part["firing_rate_sum"][name] for part in val_parts) / n_samples)
        values[f"{name}/val_dormant_frac"] = dormant_frac(sum(part["fire_counts"][name] for part in val_parts))
    return values


def metrics_row(epoch: int, seconds: float, lr: float, train_values: dict[str, float],
                val_values: dict[str, float], layer_names: tuple[str, ...]) -> dict:
    """指標 csv 的一列：epoch、time（這個 epoch 花幾秒）、lr，接著不分層的指標，再照層的順序每層一組。
    每一組裡 train 的照名字排，接著 val 的照名字排。例：loss、val_accuracy、val_loss、conv1/dormant_frac、
    conv1/firing_rate、conv1/grad_norm、conv1/val_dormant_frac、conv1/val_firing_rate…
    （JAX 交回的 dict 照 key 排序，不能靠 train step 寫的順序。）指標名前面不是層名時 raise ValueError。"""
    row = {"epoch": epoch, "time": seconds, "lr": lr}
    groups = (None, *layer_names)
    for values in (train_values, val_values):
        unknown = [key for key in values if _layer_of(key) not in groups]
        if unknown:
            raise ValueError(f"指標 {unknown} 的層名不在網路裡；分層的指標寫成 <層名>/<指標>，層名是 {list(layer_names)}")
    for group in groups:
        for values in (train_values, val_values):
            row.update((key, values[key]) for key in sorted(values) if _layer_of(key) == group)
    return row


def _layer_of(key: str) -> str | None:
    """指標名 <層名>/<指標> 的層名；不分層的（例如 loss）是 None。"""
    return key.split("/", 1)[0] if "/" in key else None

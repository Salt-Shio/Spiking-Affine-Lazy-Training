"""量化資料夾的 conv、FC 層匯出成 SALT-FPGA RTL 用的 .mem 檔,格式見 salt_core.fpga_export。

權重碼位元寬 b 取 model.npz 中繼資料的 spec.bits(example.quantize 寫的)。
FC 的權重、門檻照硬體參數 n_col(每列幾顆神經元)打包,由 --fc-cols 給,所有 FC 層共用;換 n_col 要重新匯出。

用法(在 repo 根目錄):python -m tools.export_fpga <量化資料夾> --out-dir <輸出目錄> [--fc-cols <n_col>]
輸出:<輸出目錄>/<層名>_weight.mem、<層名>_threshold.mem、<層名>_decay.mem;不 fire 的 FC 層沒有門檻檔
"""
import argparse
import sys
from pathlib import Path

from salt_core.fpga_export import write_conv_layer_mem, write_fc_layer_mem
from salt_core.io import load_quantized
from salt_core.layers import ConvLayer, FCLayer

MODEL_FILENAME = "model.npz"


def export(quant_dir: Path, out_dir: Path, fc_cols: int | None) -> None:
    """quant_dir/model.npz 的每一層寫進 out_dir。

    中繼資料沒有 spec.bits、網路有 FC 層但 fc_cols 是 None、或有 conv、FC 以外的層時 raise ValueError,
    這三種在寫任何檔之前就檢查。
    """
    model = load_quantized(quant_dir / MODEL_FILENAME)
    weight_width = model.metadata.get("spec", {}).get("bits")
    if weight_width is None:
        raise ValueError(f"{quant_dir / MODEL_FILENAME} 的中繼資料沒有 spec.bits")
    layers = model.network.layers
    unsupported = [layer.name for layer in layers if not isinstance(layer, (ConvLayer, FCLayer))]
    if unsupported:
        raise ValueError(f"不支援的層:{unsupported},只匯出 conv、FC")
    if fc_cols is None and any(isinstance(layer, FCLayer) for layer in layers):
        raise ValueError("網路有 FC 層,要用 --fc-cols 給 n_col")
    for layer, params in zip(layers, model.params):
        if isinstance(layer, ConvLayer):
            paths = write_conv_layer_mem(out_dir, layer, params, weight_width)
        else:
            paths = write_fc_layer_mem(out_dir, layer, params, weight_width, fc_cols)
        print(f"{layer.name}:" + "、".join(str(p) for p in paths.values()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("quant_dir", type=Path, help="量化資料夾(裡面有 model.npz)")
    parser.add_argument("--out-dir", type=Path, required=True, help="輸出目錄,不存在會建立")
    parser.add_argument("--fc-cols", type=int, default=None,
                        help="FC 層每列幾顆神經元 n_col,所有 FC 層共用;網路有 FC 層時必填")
    args = parser.parse_args()
    export(args.quant_dir, args.out_dir, args.fc_cols)
    return 0


if __name__ == "__main__":
    sys.exit(main())

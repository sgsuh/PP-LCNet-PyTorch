"""Export PP-LCNet to ONNX and check it against PyTorch with ONNX Runtime.

The graph has input "input" (N, 3, H, W, dynamic N) and output "logits".
BatchNorm is folded into the convs and inference-mode dropout into a constant scale.

--checkpoint takes a file saved by tools/train.py --ckpt; scale, number of classes,
ablation switches and image size are read from it.

Examples:
    python tools/export_onnx.py --scale 1.0 --weights PPLCNet_x1_0_pretrained.pdparams \
        --out PPLCNet_x1_0.onnx
    python tools/export_onnx.py --checkpoint run.pth --out run.onnx
"""

import argparse

from pplcnet import PPLCNet
from pplcnet.checkpoint import model_from_checkpoint
from pplcnet.convert import load_pretrained
from pplcnet.export import check_onnx, export_onnx


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--scale", type=float, help="1000-class model; combine with --weights")
    source.add_argument("--checkpoint", help="training checkpoint from tools/train.py --ckpt")
    parser.add_argument("--weights", help=".pdparams/.pth file, or 'official' to download")
    parser.add_argument("--ssld", action="store_true", help="with --weights official")
    parser.add_argument("--out", required=True)
    parser.add_argument("--image-size", type=int,
                        help="default: training size of --checkpoint, otherwise 224")
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--static-batch", action="store_true")
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()

    image_size = args.image_size or 224
    if args.checkpoint:
        if args.weights or args.ssld:
            parser.error("--weights/--ssld cannot be combined with --checkpoint")
        model, checkpoint = model_from_checkpoint(args.checkpoint)
        image_size = args.image_size or checkpoint["image_size"]
    else:
        model = PPLCNet(scale=args.scale)
        if args.weights:
            load_pretrained(model, True if args.weights == "official" else args.weights,
                            use_ssld=args.ssld)
    export_onnx(model, args.out, image_size=image_size, opset=args.opset, dynamic_batch=not args.static_batch)
    print(f"Saved {args.out}")
    if not args.no_check:
        diff = check_onnx(model, args.out, image_size=image_size)
        print(f"max |logit diff| vs PyTorch (ONNX Runtime CPU): {diff:.2e}")


if __name__ == "__main__":
    main()

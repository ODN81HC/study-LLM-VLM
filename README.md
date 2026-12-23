# study-LLM-VLM
Study LLM/VLM with C++ and integrate this to TensorRT and CUDA

## Export .engine file
Please run `scripts/export_yoloworld_dynamic.py` to get CLIP tokenizer folder beforehand.
```bash
# 1. CLIP Text Encoder (N = 1..64 classes)
trtexec --onnx=models/clip_text.onnx --saveEngine=models/clip_text.engine \
  --minShapes=input_ids:1x77,attention_mask:1x77 \
  --optShapes=input_ids:8x77,attention_mask:8x77 \
  --maxShapes=input_ids:64x77,attention_mask:64x77

# 2. Dynamic 2-Input YOLO-World (N = 1..64 classes)
trtexec --onnx=models/yoloworld_dynamic.onnx --saveEngine=models/yoloworld_dynamic.engine \
  --minShapes=images:1x3x640x640,txt_feats:1x1x512 \
  --optShapes=images:1x3x640x640,txt_feats:1x8x512 \
  --maxShapes=images:1x3x640x640,txt_feats:1x64x512
```

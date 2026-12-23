import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLOWorld
from transformers import CLIPTextModelWithProjection, CLIPTokenizer
import types

clip_model_name = "openai/clip-vit-base-patch32"
tokenizer = CLIPTokenizer.from_pretrained(clip_model_name)
tokenizer.save_pretrained("./clip_tokenizer") # Save vocab.json and merges

clip_model = CLIPTextModelWithProjection.from_pretrained(clip_model_name).eval()

class ClipTextWrapper(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.clip_model = clip_model

    def forward(self, input_ids, attention_mask=None):
        out = self.clip_model(input_ids=input_ids, attention_mask=attention_mask).text_embeds
        return F.normalize(out, p=2, dim=-1)

# 77 is the token length of CLIP
# 2 is the trick for batch size
input_ids = torch.zeros((2, 77), dtype=torch.int32)
attention_mask = torch.ones((2, 77), dtype=torch.int32)

torch.onnx.export(
    ClipTextWrapper(clip_model),
    (input_ids, attention_mask),
    "models/clip_text.onnx",
    input_names=["input_ids", "attention_mask"],
    output_names=["txt_feats"],
    dynamic_axes={"input_ids": {0: "N"}, "attention_mask": {0: "N"}, "txt_feats": {0: "N"}},
    opset_version=14,
)

yolo = YOLOWorld("/home/tonan/study/cpp_study/study-LLM-VLM/yolov8s-worldv2.pt")
world_model = yolo.model.eval()
head = world_model.model[-1]

def dynamic_forward(self, x, text):
    feats = list(x)
    for i in range(self.nl):
        x[i] = torch.cat((self.cv2[i](x[i]), self.cv4[i](self.cv3[i](x[i]), text)), 1)
    x_cat = torch.cat([xi.flatten(2) for xi in x], 2)  # dynamic [1, 64 + N, 8400]
    reg_ch = self.reg_max * 4
    boxes = x_cat[:, :reg_ch, :]
    scores = x_cat[:, reg_ch:, :]
    preds = {"boxes": boxes, "scores": scores, "feats": feats}
    return self._inference(preds)

head.forward = types.MethodType(dynamic_forward, head)

class DynamicYoloWorldWrapper(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, images, txt_feats):
        preds = self.m.predict(images, txt_feats=txt_feats)
        return preds[0] if isinstance(preds, (tuple, list)) else preds

dummy_img = torch.randn(1, 3, 640, 640)
dummy_txt = torch.randn(1, 4, 512)

wrapper = DynamicYoloWorldWrapper(world_model)
with torch.no_grad():
    wrapper(dummy_img, dummy_txt)

torch.onnx.export(
    DynamicYoloWorldWrapper(world_model),
    (dummy_img, dummy_txt),
    "models/yoloworld_dynamic.onnx",
    input_names=["images", "txt_feats"],
    output_names=["output0"],
    dynamic_axes={"txt_feats": {1: "N"}, "output0": {1: "outputs"}},
    opset_version=14,
    dynamo=False
)
print("Exported both ONNX models successfully!")

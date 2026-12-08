"""YOLO11n demo via ONNX Runtime (avoids torchvision NMS mismatch in this venv).
Input: yolo_bus.jpg (Ultralytics sample). Output: yolo_demo_result.png + yolo_demo_output.txt
"""
import time, numpy as np, onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

IMG="yolo_bus.jpg"; MODEL="yolo11n.onnx"; OUT="yolo_demo_result.png"
NAMES={0:"person",1:"bicycle",2:"car",3:"motorcycle",5:"bus",7:"truck",9:"traffic light",16:"dog",63:"laptop"}
# full COCO names for the classes we may see
COCO=["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"]

def nms(boxes, scores, iou_thr=0.45):
    idx=np.argsort(scores)[::-1]; keep=[]
    while len(idx):
        i=idx[0]; keep.append(i)
        if len(idx)==1: break
        x1=np.maximum(boxes[i,0],boxes[idx[1:],0]); y1=np.maximum(boxes[i,1],boxes[idx[1:],1])
        x2=np.minimum(boxes[i,2],boxes[idx[1:],2]); y2=np.minimum(boxes[i,3],boxes[idx[1:],3])
        inter=np.maximum(0,x2-x1)*np.maximum(0,y2-y1)
        area_i=(boxes[i,2]-boxes[i,0])*(boxes[i,3]-boxes[i,1])
        area=(boxes[idx[1:],2]-boxes[idx[1:],0])*(boxes[idx[1:],3]-boxes[idx[1:],1])
        iou=inter/(area_i+area-inter+1e-9)
        idx=idx[1:][iou<iou_thr]
    return keep

t0=time.time()
img=Image.open(IMG).convert("RGB"); W,H=img.size
# letterbox to 640
scale=min(640/W,640/H); nw,nh=int(W*scale),int(H*scale)
resized=img.resize((nw,nh)); canvas=Image.new("RGB",(640,640),(114,114,114))
padx, pady=(640-nw)//2,(640-nh)//2; canvas.paste(resized,(padx,pady))
arr=np.array(canvas).astype(np.float32)/255.0
arr=np.transpose(arr,(2,0,1))[None]
sess=ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
out=sess.run(None,{sess.get_inputs()[0].name:arr})[0]  # (1,84,8400)
pred=out[0].T  # (8400,84)
boxes_cxcywh=pred[:,:4]; scores=pred[:,4:]
cls=np.argmax(scores,axis=1); conf=np.max(scores,axis=1)
mask=conf>0.25
boxes_cxcywh,cls,conf=boxes_cxcywh[mask],cls[mask],conf[mask]
# cxcywh (640) -> xyxy in original image coords
cx,cy,w,h=boxes_cxcywh[:,0],boxes_cxcywh[:,1],boxes_cxcywh[:,2],boxes_cxcywh[:,3]
x1=(cx-w/2-padx)/scale; y1=(cy-h/2-pady)/scale; x2=(cx+w/2-padx)/scale; y2=(cy+h/2-pady)/scale
boxes=np.stack([x1,y1,x2,y2],axis=1)
keep=nms(boxes,conf)
dt=time.time()-t0
draw=ImageDraw.Draw(img)
lines=[]
for i in keep:
    x1,y1,x2,y2=[float(v) for v in boxes[i]]; c=int(cls[i]); s=float(conf[i])
    label=f"{COCO[c]} {s:.2f}"; lines.append(label)
    draw.rectangle([x1,y1,x2,y2],outline=(255,0,0),width=3)
    draw.rectangle([x1,y1-18,x1+len(label)*9,y1],fill=(255,0,0))
    draw.text((x1+2,y1-16),label,fill=(255,255,255))
img.save(OUT)
print(f"image {W}x{H}, inference {dt:.2f}s, detections after NMS: {len(keep)}")
for i in keep:
    print(f"  {COCO[int(cls[i])]} conf={float(conf[i]):.2f} box=({boxes[i][0]:.0f},{boxes[i][1]:.0f},{boxes[i][2]:.0f},{boxes[i][3]:.0f})")
with open("yolo_demo_output.txt","w") as f:
    f.write(f"YOLO11n (yolo11n.pt -> yolo11n.onnx), ONNX Runtime CPU, image yolo_bus.jpg {W}x{H}\n")
    f.write(f"inference {dt:.2f}s, detections {len(keep)}\n")
    for i in keep:
        f.write(f"{COCO[int(cls[i])]} conf={float(conf[i]):.2f} box=({boxes[i][0]:.0f},{boxes[i][1]:.0f},{boxes[i][2]:.0f},{boxes[i][3]:.0f})\n")

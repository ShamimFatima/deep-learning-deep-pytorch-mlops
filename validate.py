import json, os, urllib.request

os.chdir(os.path.expanduser("~/dl-lab"))
results=[]

def check(name, fn):
    try:
        ok, detail=fn()
    except Exception as e:
        ok, detail=False, f"{type(e).__name__}: {e}"
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} -- {detail}")

def load(p):
    with open(p) as f:
        return json.load(f)

def t1():
    r=load("runs/task1_autograd.json")
    ok=(r["max_grad_diff"]<1e-8 and abs(r["b"]-1)<.05
        and all(abs(a-b)<.05 for a,b in zip(r["w"],[2,-3,.5])))
    return ok, f"gradient diff {r['max_grad_diff']:.1e}"

def t2():
    r=load("runs/task2_data.json")
    ok=(r["sizes"]=={"train":55000,"val":5000,"test":10000}
        and abs(r["mean"]-.286)<.002 and abs(r["std"]-.353)<.002)
    return ok, f"sizes {r['sizes']}"

def t3():
    r=load("runs/mlp_result.json")
    ok=(r["params"]==235146 and r["test_acc"]>=.85
        and os.path.exists("models/mlp_best.pt"))
    return ok, f"MLP accuracy {r['test_acc']:.4f}"

def t4():
    g,f=load("runs/grad_flow.json"),load("runs/task4_fixed.json")
    ok=(g["sigmoid"]["ratio"]<1e-3*g["relu_kaiming"]["ratio"]
        and f["val_acc"]>=.82 and f["eval_deterministic"] is True)
    return ok, f"fixed validation accuracy {f['val_acc']:.4f}"

def t5():
    r=load("runs/regularization.json")
    ok=(r["dropout_wd"]["gap"]<r["no_reg"]["gap"]
        and r["no_reg"]["final_val_loss"]>1.2*r["no_reg"]["best_val_loss"]
        and r["early_stopping"]["stopped_epoch"]<40)
    return ok, f"gap {r['no_reg']['gap']:.3f} -> {r['dropout_wd']['gap']:.3f}"

def t6():
    c,m=load("runs/cnn_result.json"),load("runs/mlp_result.json")
    ok=(c["params"]==218682 and c["test_acc"]>=.89
        and c["test_acc"]>m["test_acc"]
        and os.path.getsize("runs/curves.png")>0)
    return ok, f"CNN {c['test_acc']:.4f}, MLP {m['test_acc']:.4f}"

def t7():
    r=load("runs/lstm_result.json")
    ok=r["test_mse"]<.6*r["naive_mse"] and r["test_mse"]<.02
    return ok, f"LSTM MSE {r['test_mse']:.4f}, naive {r['naive_mse']:.4f}"

def t8_export():
    e,c=load("runs/export_result.json"),load("runs/cnn_result.json")
    ok=(e["diff_onnx"]<1e-4 and e["diff_torchscript"]<1e-4
        and abs(e["onnx_test_acc"]-c["test_acc"])<.002)
    return ok, f"ONNX diff {e['diff_onnx']:.1e}, accuracy {e['onnx_test_acc']:.4f}"

def t8_api():
    with urllib.request.urlopen("http://127.0.0.1:8000/health",timeout=5) as r:
        h=json.load(r)
    with open("runs/sample_0.json","rb") as f:
        body=f.read()
    req=urllib.request.Request(
        "http://127.0.0.1:8000/predict",data=body,
        headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=5) as r:
        p=json.load(r)
    return h.get("status")=="ok" and p["class_name"]=="Ankle boot", \
        f"health {h.get('status')}, prediction {p['class_name']}"

check("Task 1 autograd",t1)
check("Task 2 data pipeline",t2)
check("Task 3 MLP baseline",t3)
check("Task 4 gradient flow",t4)
check("Task 5 regularisation",t5)
check("Task 6 CNN",t6)
check("Task 7 LSTM",t7)
check("Task 8 TorchScript and ONNX",t8_export)
check("Task 8 REST API",t8_api)

print(f"\n{sum(results)}/{len(results)} checks passed")
if not all(results):
    raise SystemExit(1)

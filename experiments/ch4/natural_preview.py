"""Generate a local, train-only viewer without putting answers in the upload folder."""
from collections import defaultdict
import json
import re

from experiments.ch4.natural_dataset import DEST, SUMMARY, digest


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>第四章 · 自然问答训练集</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f5f1;color:#183632;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1300px;padding:clamp(14px,3vw,40px);margin:auto}
small,footer{font-size:14px;color:#4d6864}h1{margin:4px 0 16px;font-size:clamp(23px,3vw,32px);letter-spacing:.02em}
nav,.row{display:flex;align-items:center;flex-wrap:wrap;gap:10px}nav{margin:0 0 18px}#stat{margin-left:auto;font-variant-numeric:tabular-nums}
button,select,input{font:inherit;color:inherit;padding:7px 13px;border:1px solid #becbc5;background:white;border-radius:8px}
button,select,summary{cursor:pointer}button:hover,button:focus-visible{color:white;background:#086b5e}button:disabled{opacity:.4;cursor:default}
input{flex:1;min-width:130px;max-width:400px}
article{display:grid;grid-template-columns:1.4fr 1fr;gap:4%;padding:2.5%;background:white;border:1px solid #dbe1da;border-radius:15px}
figure{margin:0;display:grid;background:#f6f7f7;border-radius:10px;place-items:center;min-height:360px}
img{display:block;max-width:100%;max-height:65vh;object-fit:contain;cursor:zoom-in}
section{min-width:0;padding:4px 0;overflow-wrap:anywhere}strong{color:#006c5a;font-size:21px}p{font-size:19px;line-height:1.45;margin:6px 0 12px}
.qa{padding:19px 0;border-top:1px solid #e3e8e6;margin-top:14px}summary{font-size:15px;color:#006c5a}details div{background:#e8f4ee;padding:10px;margin-top:6px;border-radius:8px}
footer{margin-top:14px} [hidden]{display:none!important}
@media(max-width:760px){article{display:block;padding:16px}figure{min-height:120px}img{max-height:50vh}section{padding-top:16px}#stat{margin:0}input{flex-basis:100%}}
</style>
<main><small>第四章　/　视觉 KV 召回预算　/　训练样本</small>
<h1>自然问答训练集</h1>
<nav><select aria-label="选择数据源" id="ds"><option value="">全部来源</option></select>
<input aria-label="搜索原题或编号" id="query" placeholder="搜索英文题干或样本编号">
<span id="stat" aria-live="polite"></span><button id="prev">← 上一张</button><button id="next">下一张 →</button></nav>
<article id="panel"><figure><a id="open" target="_blank" rel="noopener"><img alt="训练集原图" id="image"></a></figure>
<section><strong id="name"></strong><div><small id="info"></small></div><div id="items"></div></section></article>
<footer>360 张图 · 600 道训练题　｜　点击图片可查看原图，键盘左右键可翻页。这里只显示训练集，参考答案仅在本地查看。</footer></main>
<script>
const data=__TRAIN__, el=id=>document.getElementById(id);
let subset=data, pos=0;
for(const source of [...new Set(data.map(r=>r.ds))].sort())el("ds").add(new Option(source,source));
function add(parent,tag,text){const node=document.createElement(tag);node.textContent=text;parent.append(node);return node}
function render(){
 const entry=subset[pos];el("panel").hidden=!entry;el("prev").disabled=pos===0;el("next").disabled=pos+1>=subset.length;
 el("stat").textContent=entry?(pos+1)+" / "+subset.length+" 张":"没有匹配项";
 if(!entry)return;
 el("image").src=el("open").href=entry.path;
 el("name").textContent=entry.ds;
 el("info").textContent=entry.size+" 像素　·　"+entry.qs.length+" 道原题";
 el("items").replaceChildren();
 for(const [id,q,answer] of entry.qs){
  const row=add(el("items"),"div","");row.className="qa";add(row,"small",id);add(row,"p",q);
  const detail=add(row,"details","");add(detail,"summary","查看参考答案");add(detail,"div",answer);
 }
}
function filter(){
 const ds=el("ds").value,query=el("query").value.toLowerCase().trim();
 subset=data.filter(r=>(!ds||r.ds===ds)&&r.qs.some(([id,q])=>(id+" "+q).toLowerCase().includes(query)));
 pos=0;render();
}
el("query").oninput=el("ds").onchange=filter;
el("prev").onclick=()=>{if(pos>0){pos--;render()}};
el("next").onclick=()=>{if(pos+1<subset.length){pos++;render()}};
document.onkeydown=e=>{if(!["SELECT","INPUT"].includes(e.target.tagName)){
 if(e.key==="ArrowLeft")el("prev").click();if(e.key==="ArrowRight")el("next").click();
}};render();
</script></html>"""


def render(data, expected):
    if digest(data) != expected:
        raise ValueError("Training manifest changed")
    grouped = defaultdict(list)
    for line in data.splitlines():
        q = json.loads(line)
        if (q["split"] != "train" or not q["uid"].startswith("train-")
                or not re.fullmatch(r"(chart|doc|text|table|vqa)/[\w.-]+\.(png|jpg|jpeg)", q["image_path"])):
            raise ValueError("Only train images are available in this viewer")
        grouped[q["image_path"]].append(q)
    items = [dict(path=path, ds=rows[0]["dataset"], size=f"{rows[0]['width']} × {rows[0]['height']}",
                  qs=[[q["uid"], q["question"], q["reference"]] for q in rows])
             for path, rows in grouped.items()]
    return PAGE.replace("__TRAIN__", json.dumps(items, ensure_ascii=False).replace("<", "\\u003c"))


if __name__ == "__main__":
    sha = json.loads(SUMMARY.read_bytes())["splits"]["train"]["references_sha256"]
    viewer = render((DEST/"local/train.jsonl").read_bytes(), sha)
    (DEST/"index.html").write_bytes(viewer.encode())

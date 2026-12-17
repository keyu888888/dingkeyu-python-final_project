"""Streamlit client for the course's NumPy OpenCLIP retrieval functions."""
import base64
from io import BytesIO
import json
from pathlib import Path
from threading import Lock

import streamlit as st
from PIL import Image

from test import Test


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "demo_data"
GALLERY = json.loads((DATA / "cases.json").read_text(encoding="utf-8"))["gallery"]
LABELS = ["人物与画作", "冰淇淋", "历史肖像", "服装店", "水上鸟群",
          "创始人合影", "老爷车", "大熊猫", "素描", "画作修复"]
TEXT, PHOTO = "文字找图片", "图片找文字"


@st.cache_resource
def engine():
    """Share gallery embeddings and serialize access to the tokenizer cache."""
    weights = ROOT / "openclip.npz"
    if not weights.exists() or weights.stat().st_size < 1024:
        raise FileNotFoundError("缺少完整权重，请在项目目录执行 git lfs pull。")
    return Test(), Lock()


@st.cache_data
def styles():
    """Use the original photos as backgrounds for keyboard-accessible buttons."""
    css = (ROOT / "web.css").read_text(encoding="utf-8")
    for index, row in enumerate(GALLERY):
        data = base64.b64encode((DATA / row["image"]).read_bytes()).decode("ascii")
        css += f".st-key-photo_{index} button {{ --photo: url(data:image/jpeg;base64,{data}); }}"
        if index == 4:
            css += f".mast {{ --landscape: url(data:image/jpeg;base64,{data}); }}"
    return css


def search(mode, value, label):
    """Keep rankings in the current session so changing Top-K is instant."""
    st.session_state.pop("ranking", None)
    with st.spinner("正在检索，首次加载模型约需几十秒…"):
        try:
            model, lock = engine()
            with lock:
                retrieve = model.text_to_image if mode == TEXT else model.image_to_text
                results = retrieve(value, top_k=len(GALLERY))
        except (OSError, ValueError, KeyError, Image.DecompressionBombError) as error:
            st.error(f"检索未完成，请检查模型和图片文件。{error}")
            return
    st.session_state.ranking = (label, results)


def reset_results():
    st.session_state.pop("ranking", None)


def select_sample(index):
    st.session_state.mode = PHOTO
    st.session_state.upload_id = st.session_state.get("upload_id", 0) + 1
    st.session_state.pending_sample = index


def upload_query():
    upload = st.file_uploader("选择图片", type=["jpg", "jpeg", "png", "webp"],
                              key=f"upload_{st.session_state.get('upload_id', 0)}",
                              on_change=reset_results, max_upload_size=10, label_visibility="collapsed")
    if upload:
        data = upload.getvalue()
        try:
            with Image.open(BytesIO(data)) as photo:
                if photo.format not in {"JPEG", "PNG", "WEBP"} or photo.width * photo.height > 16000000:
                    st.warning("请选择 1600 万像素以内的 JPG、PNG 或 WebP 图片。")
                    return
                photo.load()
                st.image(photo, width=210)
        except (OSError, ValueError, Image.DecompressionBombError):
            st.error("无法读取这张图片，请换一张完整的 JPG、PNG 或 WebP 图片。")
            return
        if st.button("查找匹配文字", type="primary"):
            search(PHOTO, BytesIO(data), upload.name)
    if "pending_sample" in st.session_state:
        index = st.session_state.pop("pending_sample")
        search(PHOTO, DATA / GALLERY[index]["image"], LABELS[index])


def show_results(label, results):
    """Display original news fields and signed cosine scores in rank order."""
    st.markdown("### 检索结果")
    st.caption(f"查询 · {label}　 /　前 {len(results)} 条")
    first = results[0]
    left, right = st.columns([1.1, 1])
    left.image(first["image"], width="stretch")
    with right:
        st.html(f'<div class="eyebrow">TOP 01　/　余弦相似度 {first["score"]:.4f}</div>')
        st.subheader(first["headline"])
        st.write(first["caption"])
        st.link_button("阅读原文 ↗", first["url"])
    st.markdown("#### 相似度排名")
    st.caption("余弦相似度范围为 −1 到 1，条形从零点向两侧延伸。点击标题展开详情。")
    for rank, item in enumerate(results, 1):
        score = item["score"]
        start = min(50, 50 + score * 50)
        with st.expander(f'{rank:02}　{item["headline"]}'):
            thumb, detail = st.columns([1, 3])
            thumb.image(item["image"], width="stretch")
            detail.write(item["caption"])
            detail.link_button("查看原文", item["url"], key=f"link_{rank}")
        st.html(f'<div class="score"><div><i style="left:{start}%;width:{abs(score)*50}%"></i></div>'
                f'<b>{score:.4f}</b></div>')


def main():
    st.set_page_config(page_title="图文索引 · OpenCLIP", page_icon="🔎", layout="wide")
    st.html(f"<style>{styles()}</style>")
    st.html('<div class="mast"><div class="eyebrow">OPENCLIP　 /　 ViT-B-32</div>'
            '<h1>图文索引</h1><p>用一句话找照片，或从照片找回新闻标题与说明。</p></div>')
    navigation, count = st.columns([4, 1], vertical_alignment="bottom")
    mode = navigation.segmented_control("检索方向", [TEXT, PHOTO], default=TEXT, key="mode",
                                        on_change=reset_results, required=True, label_visibility="collapsed")
    limit = count.selectbox("Top-K", range(1, len(GALLERY) + 1), index=2,
                            format_func=lambda number: f"前 {number} 条", label_visibility="collapsed")
    if mode == TEXT:
        with st.form("search", border=False):
            entry, submit = st.columns([5, 1], vertical_alignment="bottom")
            query = entry.text_input("输入描述", placeholder="描述你想找的画面，例如 a vintage car",
                                     label_visibility="collapsed", max_chars=500).strip()
            submitted = submit.form_submit_button("检索", type="primary", width="stretch")
        if submitted:
            if query:
                search(TEXT, query, query)
            else:
                reset_results()
                st.warning("请输入一句描述，再开始检索。")
    else:
        upload_query()
    if "ranking" in st.session_state:
        label, results = st.session_state.ranking
        show_results(label, results[:limit])
    st.html('<div class="gallery-title"><strong>探索图库</strong><span>10 张新闻照片 · 点击图片查找文字</span></div>')
    for offset in (0, 5):
        for index, column in enumerate(st.columns(5), offset):
            column.button(LABELS[index], key=f"photo_{index}", width="stretch",
                          on_click=select_sample, args=(index,))


if __name__ == "__main__":
    main()

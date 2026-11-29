
import shutil
import tarfile
import urllib.request
import zipfile
import streamlit as st
import numpy as np

from pathlib import Path
from PIL import Image, ImageOps
from sklearn.metrics.pairwise import cosine_similarity

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.utils import img_to_array


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
FEATURES_FILE = BASE_DIR / "image_features.npz"
DATASET_ROOT = BASE_DIR / "dataset" / "images" / "caltech-101"

DATASET_DIR = DATASET_ROOT / "101_ObjectCategories"


DATASET_URL = "https://huggingface.co/datasets/HuggingFaceM4/Caltech-101/resolve/main/caltech-101.zip"

@st.cache_resource
def ensure_dataset():

    if DATASET_DIR.exists() and any(DATASET_DIR.rglob("*.jpg")):
        return

    DATASET_ROOT.mkdir(parents=True, exist_ok=True)

    zip_path = BASE_DIR / "caltech-101.zip"

    urllib.request.urlretrieve(DATASET_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(DATASET_ROOT)

    compressed_folder = DATASET_ROOT / "caltech-101"

    for archive_path in compressed_folder.glob("*.gz"):

        with tarfile.open(archive_path, "r:gz") as archive:
            archive.extractall(DATASET_ROOT)

    shutil.rmtree(compressed_folder, ignore_errors=True)

    zip_path.unlink(missing_ok=True)

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            "Caltech-101 images were not extracted correctly."
        )

st.set_page_config(
    page_title="VisionSearchAI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed"
)
with st.spinner(
    "Preparing Caltech-101 dataset... "
    "This may take a few minutes on the first launch."
):
    ensure_dataset()

# ==========================================
# 2. PROFESSIONAL DESIGN
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root{--bg:#070914;--panel:#101426;--panel2:#151b31;--line:rgba(151,166,255,.15);--muted:#929bb8;--text:#f5f6ff;--blue:#6b8cff;--violet:#a477ff;--cyan:#6be3ef;--surface:#0d1428;--surface2:#121c35;--glow:rgba(103,126,255,.22);}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{color:var(--text);background:radial-gradient(ellipse at 8% 8%,rgba(58,91,205,.23),transparent 32%),radial-gradient(ellipse at 94% 18%,rgba(139,74,220,.20),transparent 30%),linear-gradient(145deg,#070914,#090d1d 55%,#0b0b1b);background-attachment:fixed}
.stApp:before{content:'';position:fixed;inset:0;pointer-events:none;opacity:.16;background-image:linear-gradient(rgba(148,163,255,.055) 1px,transparent 1px),linear-gradient(90deg,rgba(148,163,255,.055) 1px,transparent 1px);background-size:44px 44px;mask-image:linear-gradient(to bottom,black,transparent 78%);z-index:0}
[data-testid="stHeader"]{background:rgba(7,9,20,.72)}
[data-testid="stSidebar"]{display:none}
.block-container{max-width:1480px;padding-top:1.2rem;padding-bottom:4rem}
/* top navigation */
.navbar{display:flex;align-items:center;justify-content:space-between;padding:13px 18px;margin:0 0 22px;border:1px solid rgba(160,174,255,.13);border-radius:18px;background:rgba(15,20,39,.78);backdrop-filter:blur(18px);box-shadow:0 10px 35px rgba(0,0,0,.18)}
.brand{display:flex;align-items:center;gap:11px;font-family:'Space Grotesk',sans-serif;font-size:1.05rem;font-weight:700;letter-spacing:-.03em;color:#fff}
.brand-mark{display:grid;place-items:center;width:35px;height:35px;border-radius:11px;background:linear-gradient(135deg,#568dff,#a36cff);box-shadow:0 5px 20px rgba(113,111,255,.35);font-size:1.05rem}
.nav-right{display:flex;align-items:center;gap:10px;color:#aeb8d2;font-size:.82rem}
.live-dot{width:7px;height:7px;border-radius:50%;background:#55e6b1;display:inline-block;box-shadow:0 0 12px #55e6b1;margin-right:6px}
/* hero */
.hero{position:relative;overflow:hidden;display:flex;align-items:center;justify-content:space-between;gap:24px;padding:48px 50px;margin:0 0 32px;border:1px solid rgba(145,158,255,.2);border-radius:26px;background:linear-gradient(112deg,rgba(22,39,76,.96),rgba(35,25,73,.94) 62%,rgba(20,27,55,.96));box-shadow:0 22px 70px rgba(0,0,0,.28)}
.hero:before{content:'';position:absolute;width:360px;height:360px;right:-100px;top:-190px;border-radius:50%;background:rgba(121,112,255,.28);filter:blur(24px)}
.hero:after{content:'';position:absolute;width:230px;height:230px;right:18%;bottom:-190px;border-radius:50%;background:rgba(74,165,255,.19);filter:blur(30px)}
.hero-copy{position:relative;z-index:1;max-width:820px}
.eyebrow{display:inline-flex;align-items:center;gap:8px;color:#b7c7ff;font-size:.72rem;font-weight:800;letter-spacing:.17em;text-transform:uppercase}
.hero h1{font-family:'Space Grotesk',sans-serif;color:#fff;font-size:clamp(2.3rem,4.4vw,4rem);line-height:1.04;font-weight:700;letter-spacing:-.065em;margin:18px 0 14px}
.hero h1 span{background:linear-gradient(90deg,#83c4ff,#b49aff 55%,#e0a9ff);-webkit-background-clip:text;background-clip:text;color:transparent}
.hero p{color:#c1cce6;font-size:1.02rem;max-width:650px;line-height:1.75;margin:0}
.hero-orb{position:relative;z-index:1;flex:0 0 190px;width:190px;height:190px;border-radius:50%;display:grid;place-items:center;background:radial-gradient(circle at 35% 30%,rgba(132,188,255,.95),rgba(112,92,255,.65) 32%,rgba(31,38,91,.25) 68%,transparent 70%);filter:drop-shadow(0 0 38px rgba(108,119,255,.38))}
.orb-inner{width:94px;height:94px;border-radius:28px;display:grid;place-items:center;border:1px solid rgba(255,255,255,.28);background:linear-gradient(145deg,rgba(255,255,255,.2),rgba(255,255,255,.04));backdrop-filter:blur(12px);font-size:2.8rem;transform:rotate(-9deg)}
/* sections and cards */
.section-kicker{color:#8da8ff;font-size:.72rem;font-weight:800;letter-spacing:.15em;text-transform:uppercase;margin-bottom:5px}
.section-title{color:#f5f6ff;font-family:'Space Grotesk',sans-serif;font-size:1.55rem;font-weight:700;letter-spacing:-.04em;margin:.25rem 0 .35rem}
.section-caption{color:var(--muted);font-size:.93rem;margin-bottom:1.15rem;line-height:1.65}
[data-testid="stAlert"]{background:linear-gradient(110deg,rgba(35,57,105,.62),rgba(42,31,83,.52));}
[data-testid="stTabs"]{background:rgba(12,18,36,.55);padding:8px 10px;border:1px solid var(--line);border-radius:16px}
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:8px}
[data-testid="stTabs"] button{border-radius:10px;padding:9px 14px}
.info-card{height:100%;padding:20px 21px;border:1px solid rgba(135,153,255,.18);border-radius:19px;background:linear-gradient(145deg,rgba(22,31,59,.82),rgba(10,15,31,.94));box-shadow:0 14px 38px rgba(0,0,0,.18);transition:transform .22s ease,border-color .22s ease,box-shadow .22s ease}.info-card:hover{transform:translateY(-4px);border-color:rgba(139,151,255,.48);box-shadow:0 18px 42px rgba(60,75,180,.15)}
.info-icon{font-size:1.35rem;margin-bottom:10px}.info-title{font-weight:750;color:#f5f6ff;margin-bottom:5px}.info-desc{font-size:.86rem;line-height:1.6;color:#9ea9c5}
/* uploader */
[data-testid="stFileUploader"]{padding:20px;border:1px solid rgba(126,151,255,.32);border-radius:23px;background:linear-gradient(145deg,rgba(19,30,58,.94),rgba(11,17,36,.96));box-shadow:0 18px 48px rgba(0,0,0,.22),inset 0 1px rgba(255,255,255,.035);transition:.25s ease}
[data-testid="stFileUploader"]:hover{border-color:rgba(155,143,255,.8);box-shadow:0 0 0 4px rgba(130,112,255,.08),0 20px 55px rgba(0,0,0,.28)}
[data-testid="stFileUploader"] section{background:transparent}
[data-testid="stFileUploaderDropzone"]{min-height:154px;background:linear-gradient(135deg,rgba(79,111,210,.10),rgba(133,85,219,.09));border:1px dashed rgba(151,166,255,.42);border-radius:17px;transition:background .2s ease,border-color .2s ease}
[data-testid="stFileUploaderDropzone"]:hover{background:linear-gradient(135deg,rgba(79,111,210,.17),rgba(133,85,219,.15));border-color:#a99aff}
[data-testid="stFileUploaderDropzoneInstructions"]{color:#dce4ff}
[data-testid="stFileUploaderDropzoneInstructions"] small{color:#9eadd0!important}
[data-testid="stFileUploader"] button{border-radius:11px!important;border:1px solid rgba(153,169,255,.35)!important;background:linear-gradient(120deg,#345fc5,#7047bb)!important;color:white!important;font-weight:700!important}
[data-testid="stFileUploaderFile"]{border:1px solid rgba(139,155,255,.2);border-radius:12px;background:rgba(18,27,51,.9)}
/* controls */
div.stButton>button{width:100%;min-height:3.15rem;border:1px solid rgba(255,255,255,.15);border-radius:13px;color:#fff;background:linear-gradient(100deg,#477ff5,#8056e9);font-weight:800;box-shadow:0 9px 28px rgba(85,91,220,.23);transition:transform .18s ease,box-shadow .18s ease}
div.stButton>button:hover{transform:translateY(-2px);color:#fff;border-color:rgba(185,194,255,.65);box-shadow:0 14px 32px rgba(85,91,220,.34)}
[data-testid="stMetric"]{padding:17px 18px;border-radius:16px;border:1px solid var(--line);background:linear-gradient(145deg,rgba(22,31,58,.95),rgba(13,19,37,.95))}
[data-testid="stMetricLabel"]{color:#aab6d3}[data-testid="stMetricValue"]{color:#fff;font-weight:800}
[data-testid="stImage"]{border-radius:16px;overflow:hidden;border:1px solid rgba(145,160,255,.13);box-shadow:0 10px 28px rgba(0,0,0,.20)}
[data-testid="stHorizontalBlock"]{gap:1rem}
[data-testid="stVerticalBlockBorderWrapper"]{border-color:rgba(135,153,255,.2)!important;border-radius:18px!important;background:rgba(14,21,41,.58)}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:14px;overflow:hidden}
[data-testid="stTabs"] button{color:#aab6d0;font-weight:700}[data-testid="stTabs"] button[aria-selected="true"]{color:#b7c7ff;border-bottom-color:#8c86ff}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:13px;background:rgba(17,25,47,.56)}
.stAlert{border-radius:13px;border:1px solid var(--line)}
hr{border-color:var(--line)}small,.stCaption{color:var(--muted)!important}
label{color:#dce4ff!important}
@media(max-width:850px){.hero{padding:28px 25px}.hero-orb{display:none}.hero h1{font-size:2.5rem}.block-container{padding-left:1rem;padding-right:1rem}.navbar{padding:11px 13px}}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD MOBILENETV2
# ==========================================

@st.cache_resource
def load_model():

    return MobileNetV2(
        weights="imagenet",
        include_top=False,
        pooling="avg"
    )


# ==========================================
# 4. LOAD SAVED FEATURES
# ==========================================

@st.cache_data
def load_features():

    data = np.load(FEATURES_FILE)

    features = data["features"]
    image_paths = data["image_paths"]

    if len(features) != len(image_paths):
        raise ValueError(
            "Feature count and image path count do not match."
        )

    return features, image_paths


# ==========================================
# 5. PREPROCESS IMAGE
# ==========================================

def prepare_image(image):

    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = img_to_array(image)

    image_array = preprocess_input(image_array)

    return image_array


# ==========================================
# 6. HEADER
# ==========================================

st.markdown(
    """
    <div class="navbar">
      <div class="brand"><span class="brand-mark">✦</span> VisionSearchAI</div>
      <div class="nav-right"><span><i class="live-dot"></i>AI ENGINE READY</span><span>　•　 CALTECH-101</span></div>
    </div>
    <div class="hero">
      <div class="hero-copy">
        <div class="eyebrow">✦ INTELLIGENT VISUAL DISCOVERY</div>
        <h1>Find the visual.<br><span>Feel the connection.</span></h1>
        <p>Discover images that look alike with deep learning. Upload, explore and compare visual patterns powered by MobileNetV2.</p>
      </div>
      <div class="hero-orb"><div class="orb-inner">⌕</div></div>
    </div>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 7. SEARCH SETTINGS
# ==========================================

settings_left, settings_right = st.columns([1, 2])
with settings_left:
    num_results = st.selectbox(
        "Results per uploaded image",
        [5, 10, 20],
        index=0
    )
with settings_right:
    st.markdown(
        '<div style="padding:10px 14px;margin-top:28px;border:1px solid rgba(151,166,255,.14);border-radius:12px;background:rgba(17,24,45,.72);color:#aeb9d4;font-size:.84rem;">'
        '<b style="color:#dce4ff;">AI stack</b>　 MobileNetV2　 ·　 Cosine Similarity　 ·　 Caltech-101'
        '</div>',
        unsafe_allow_html=True
    )


# ==========================================
# 8. MULTIPLE IMAGE UPLOAD
# ==========================================

st.markdown(
    '<div class="section-kicker">01 / YOUR VISUAL WORKSPACE</div><div class="section-title">Start with an image</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-caption">Drop in a single image to discover similar visuals, or add a collection to compare them side by side.</div>',
    unsafe_allow_html=True
)

uploaded_files = st.file_uploader(
    "Choose images from your computer",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)


# ==========================================
# 9. PREVIEW UPLOADED IMAGES
# ==========================================

if uploaded_files:

    st.success(
        f"{len(uploaded_files)} image(s) uploaded successfully!"
    )

    st.markdown('<div class="section-title">Your image workspace</div>', unsafe_allow_html=True)

    # Keep the preview area visually balanced:
    # one image is centered and limited in width; multiple images use
    # a consistent four-column grid.
    if len(uploaded_files) == 1:

        preview_columns = st.columns([1, 2, 1])

        with preview_columns[1]:

            preview = Image.open(uploaded_files[0])
            preview = ImageOps.exif_transpose(preview).convert("RGB")

            st.image(
                preview,
                width=420
            )

            st.caption(uploaded_files[0].name)

    else:

        preview_columns = st.columns(4)

        for index, uploaded_file in enumerate(uploaded_files):

            with preview_columns[index % 4]:

                preview = Image.open(uploaded_file)
                preview = ImageOps.exif_transpose(preview).convert("RGB")

                st.image(
                    preview,
                    width="stretch"
                )

                st.caption(uploaded_file.name)


    st.divider()

    st.markdown('<div class="section-title">Ready to discover?</div>', unsafe_allow_html=True)

    st.write(
        f"Each uploaded image will receive its own "
        f"top {num_results} matching results."
    )


    # ======================================
    # 10. SEARCH BUTTON
    # ======================================

    if st.button(
        "🔍 Find Similar Images",
        type="primary"
    ):

        try:

            with st.spinner(
                "AI is analyzing your images..."
            ):

                # Load AI components
                model = load_model()

                features, image_paths = load_features()

                
                # Find existing dataset images
                valid_indices = []
                database_paths = []
                seen_paths = set()

                # Build an image lookup from the downloaded dataset
                dataset_image_lookup = {}

                for candidate in DATASET_ROOT.rglob("*"):
                    if candidate.is_file() and candidate.suffix.lower() in {
                        ".jpg", ".jpeg", ".png"
                    }:
                        key = (
                            candidate.parent.name.casefold(),
                            candidate.name.casefold()
                        )
                        dataset_image_lookup[key] = candidate

                # Match saved features with actual dataset images
                for index, raw_path in enumerate(image_paths):

                    # Convert Windows paths to Linux-compatible paths
                    normalized_path = str(raw_path).replace("\\", "/")
                    saved_path = Path(normalized_path)

                    if saved_path.is_absolute():
                        actual_path = saved_path
                    else:
                        actual_path = BASE_DIR / saved_path

                    # Try the original path first
                    if not actual_path.is_file():

                        # Find the image using its category and filename
                        key = (
                            saved_path.parent.name.casefold(),
                            saved_path.name.casefold()
                        )

                        actual_path = dataset_image_lookup.get(key)

                    if actual_path is not None and actual_path.is_file():

                        path_key = str(actual_path.resolve()).casefold()

                        if path_key not in seen_paths:
                            seen_paths.add(path_key)
                            valid_indices.append(index)
                            database_paths.append(actual_path)

                if not valid_indices:
                    raise ValueError(
                        "No matching dataset images were found. "
                        "Please check the Caltech-101 dataset."
                    )

                database_features = features[valid_indices]

                # Prepare all uploaded images
                query_images = []

                for uploaded_file in uploaded_files:

                    uploaded_file.seek(0)

                    image = Image.open(uploaded_file).convert("RGB")

                    query_images.append(
                        prepare_image(image)
                    )

                # Extract features for all uploaded images
                query_batch = np.array(
                    query_images,
                    dtype=np.float32
                )

                query_features = model.predict(
                    query_batch,
                    verbose=0
                )

                # Calculate similarity for every query
                similarity_matrix = cosine_similarity(
                    query_features,
                    database_features
                )

            # ==================================
            # 11. DISPLAY RESULTS
            # ==================================

            st.divider()

            st.markdown(
                '<div class="section-title">'
                '🎯 Search Results'
                '</div>',
                unsafe_allow_html=True
            )

            metric1, metric2, metric3 = st.columns(3)

            metric1.metric(
                "Uploaded Images",
                len(uploaded_files)
            )

            metric2.metric(
                "Dataset Images",
                len(database_paths)
            )

            metric3.metric(
                "Results Per Image",
                num_results
            )

            st.success(
                "Image similarity search completed successfully!"
            )

            st.caption(
                "Similarity scores indicate visual similarity, "
                "not classification accuracy or probability."
            )

            # Separate tab for each uploaded image
            tabs = st.tabs([
                f"Image {i + 1}: {file.name[:18]}"
                for i, file in enumerate(uploaded_files)
            ])

            for query_index, tab in enumerate(tabs):

                with tab:

                    left, right = st.columns([1, 2])

                    with left:

                        st.markdown("#### Query Image")

                        st.image(
                            Image.open(uploaded_files[query_index]),
                            width=320
                        )

                        st.write(
                            f"**{uploaded_files[query_index].name}**"
                        )

                    with right:

                        st.markdown("#### Best Matches")

                        scores = similarity_matrix[query_index]

                        top_indices = np.argsort(scores)[::-1][
                            :num_results
                        ]

                        result_columns = st.columns(2)

                        for rank, result_index in enumerate(top_indices):

                            image_path = database_paths[result_index]

                            with result_columns[rank % 2]:

                                result_image = Image.open(
                                    image_path
                                ).convert("RGB")

                                st.image(
                                    result_image,
                                    width=300
                                )

                                st.markdown(
                                    f"**Rank #{rank + 1}**"
                                )

                                st.write(
                                    f"Similarity: "
                                    f"**{scores[result_index] * 100:.2f}%**"
                                )

                                st.caption(
                                    f"Category: {image_path.parent.name}"
                                )

                                with st.expander("Image details"):

                                    st.write(str(image_path))

        except Exception as error:

            st.error(
                f"Something went wrong: {error}"
            )


    # ==========================================
    # 12. COMPARE UPLOADED IMAGES WITH EACH OTHER
    # ==========================================

    # Show this feature only when at least two images are uploaded.
    if len(uploaded_files) > 1:

        st.divider()

        st.markdown(
            '<div class="section-title">'
            '⚖️ Compare Your Uploaded Images'
            '</div>',
            unsafe_allow_html=True
        )

        st.write(
            "Calculate the visual similarity between every pair "
            "of images you uploaded."
        )

        if st.button(
            "⚖️ Compare Uploaded Images",
            key="compare_uploaded_images",
            type="primary"
        ):

            try:

                with st.spinner(
                    "AI is comparing your uploaded images..."
                ):

                    model = load_model()

                    comparison_images = []

                    for uploaded_file in uploaded_files:

                        uploaded_file.seek(0)

                        image = Image.open(uploaded_file)
                        image = ImageOps.exif_transpose(image).convert("RGB")

                        comparison_images.append(
                            prepare_image(image)
                        )

                    comparison_batch = np.array(
                        comparison_images,
                        dtype=np.float32
                    )

                    comparison_features = model.predict(
                        comparison_batch,
                        verbose=0
                    )

                    uploaded_similarity_matrix = cosine_similarity(
                        comparison_features
                    )

                st.success("Uploaded-image comparison completed!")

                st.caption(
                    "Scores are cosine similarity measurements between "
                    "MobileNetV2 feature vectors. They are not probabilities "
                    "or classification accuracy."
                )

                st.markdown('<div class="section-title">Similarity overview</div>', unsafe_allow_html=True)

                image_names = [
                    uploaded_file.name
                    for uploaded_file in uploaded_files
                ]

                st.dataframe(
                    {
                        "Image": image_names,
                        **{
                            image_names[column]: [
                                round(
                                    float(uploaded_similarity_matrix[row, column]) * 100,
                                    2
                                )
                                for row in range(len(image_names))
                            ]
                            for column in range(len(image_names))
                        }
                    },
                    use_container_width=True,
                    hide_index=True
                )

                st.markdown('<div class="section-title">Pair-by-pair comparison</div>', unsafe_allow_html=True)

                for first_index in range(len(uploaded_files)):

                    for second_index in range(
                        first_index + 1,
                        len(uploaded_files)
                    ):

                        score = (
                            uploaded_similarity_matrix[
                                first_index,
                                second_index
                            ] * 100
                        )

                        with st.container(border=True):

                            st.write(
                                f"**{image_names[first_index]}** "
                                f"vs **{image_names[second_index]}**"
                            )

                            image_col1, image_col2, score_col = st.columns(
                                [1, 1, 1]
                            )

                            with image_col1:

                                uploaded_files[first_index].seek(0)

                                st.image(
                                    Image.open(
                                        uploaded_files[first_index]
                                    ),
                                    caption=image_names[first_index],
                                    width=280
                                )

                            with image_col2:

                                uploaded_files[second_index].seek(0)

                                st.image(
                                    Image.open(
                                        uploaded_files[second_index]
                                    ),
                                    caption=image_names[second_index],
                                    width=280
                                )

                            with score_col:

                                st.metric(
                                    "Cosine Similarity",
                                    f"{score:.2f}%"
                                )

            except Exception as error:

                st.error(
                    f"Image comparison failed: {error}"
                )

else:

    st.info(
        "✦ Your workspace is ready. Add JPG or PNG images above to start discovering visual matches."
    )

    st.markdown('<div class="section-kicker">HOW IT WORKS</div><div class="section-title">Three steps. A new way to discover.</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    cards = [
        ("01", "📤", "Upload", "Add one image or a whole set. Your visual workspace starts here."),
        ("02", "🧠", "Analyze", "MobileNetV2 turns each image into a feature representation."),
        ("03", "✦", "Discover", "Cosine similarity finds the closest visual matches in the collection."),
    ]
    for column, (number, icon, title, description) in zip((col1, col2, col3), cards):
        with column:
            st.markdown(
                f'<div class="info-card"><div style="display:flex;justify-content:space-between;align-items:center;color:#8197ff;font-size:.72rem;font-weight:800;letter-spacing:.12em"><span>STEP {number}</span><span style="font-size:1.35rem">{icon}</span></div><div class="info-title" style="font-size:1.08rem;margin-top:12px">{title}</div><div class="info-desc">{description}</div></div>',
                unsafe_allow_html=True
            )

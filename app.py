"""Image Encryption Studio: a Streamlit front end for crypto_core and metrics.

Run with:  py -m streamlit run app.py
"""
import logging
from pathlib import Path

import streamlit as st

import crypto_core as cc
import ui_helpers as ui

# ---- adjustable defaults ------------------------------------------------
DEFAULT_KEY = "mykey123"
DEFAULT_ROUNDS = 1
DEFAULT_MODE = "xor"
MAX_ROUNDS = 5
LARGE_SIDE = 2000          # warn above this many pixels on one side
# --------------------------------------------------------------------------

ENCRYPT_TYPES = ["png", "jpg", "jpeg", "bmp"]
DECRYPT_TYPES = ["png"]    # encrypted images must be lossless

log = logging.getLogger("image_encryption_studio")

st.set_page_config(page_title="Image Encryption Studio", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- cached work
@st.cache_data(show_spinner=False, max_entries=8)
def load_cached(data):
    return ui.load_image(data, LARGE_SIDE)


@st.cache_data(show_spinner=False, max_entries=6)
def encrypt_cached(img, key, rounds, mode):
    return ui.run_encrypt(img, key, rounds, mode)


@st.cache_data(show_spinner=False, max_entries=12)
def decrypt_cached(enc, key, rounds, mode):
    return ui.run_decrypt(enc, key, rounds, mode)


# ---------------------------------------------------------------- small helpers
def read_upload(upload, allowed):
    """Decoded image from an upload, or None after showing a friendly message."""
    extension = Path(upload.name).suffix.lower().lstrip(".")
    if extension not in allowed:
        st.error(f"The file type .{extension or '?'} is not supported here. "
                 f"Please upload a {', '.join(t.upper() for t in allowed)} file.")
        return None
    try:
        img, notes = load_cached(upload.getvalue())
    except ui.UserError as error:
        st.error(str(error))
        return None
    except Exception:
        log.exception("could not read upload")
        st.error("This file could not be read as an image.")
        return None
    for note in notes:
        st.warning(note)
    return img


def show(column, img, caption, show_alpha=True):
    with column:
        st.image(ui.to_display(img, show_alpha), caption=caption, width="stretch")


def settings_note(saved, rounds, mode, key):
    """Tell the user when the sidebar no longer matches the shown result."""
    differences = []
    if saved["rounds"] != rounds:
        differences.append(f"rounds {saved['rounds']}")
    if saved["mode"] != mode:
        differences.append(f"mode {saved['mode']}")
    if saved["key_digest"] != ui.key_digest(key):
        differences.append("a different key")
    if differences:
        st.caption("This result was made with " + ", ".join(differences)
                   + ". Press the button again to use the current settings.")


def has_alpha(img):
    return img.ndim == 3 and img.shape[2] == 4


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Settings")
    key = st.text_input("Secret key", value=DEFAULT_KEY, type="password",
                        help="Use the same key, rounds and mode to decrypt.")
    rounds = st.slider("Rounds", 1, MAX_ROUNDS, DEFAULT_ROUNDS)
    mode = st.radio("Diffusion mode", cc.MODES, index=cc.MODES.index(DEFAULT_MODE),
                    horizontal=True)
    if key == "":
        st.warning("Enter a secret key to continue.")
    st.caption("Each round shuffles the pixel positions with the key, then changes "
               "the pixel values. Chained mode also spreads each change forward. "
               "Decryption needs exactly the same key, rounds and mode.")

st.title("Image Encryption Studio")
st.markdown('<p class="subtitle">Keyed pixel permutation and diffusion for images.</p>',
            unsafe_allow_html=True)

tab_encrypt, tab_decrypt, tab_analysis = st.tabs(["Encrypt", "Decrypt", "Analysis"])

# ---------------------------------------------------------------- encrypt tab
with tab_encrypt:
    upload = st.file_uploader("Choose an image", type=ENCRYPT_TYPES, key="encrypt_upload",
                              help="PNG, JPG or BMP. Grayscale, RGB and RGBA work.")
    image = read_upload(upload, ENCRYPT_TYPES) if upload else None
    if upload is None:
        st.info("Upload an image to get started.")
    elif image is not None:
        st.caption(f"{upload.name}  |  {ui.describe(image)}")

    if st.button("Encrypt", type="primary", disabled=image is None or key == ""):
        with st.spinner("Encrypting..."):
            try:
                st.session_state["encrypt"] = {
                    "result": encrypt_cached(image, key, rounds, mode),
                    "name": Path(upload.name).stem, "rounds": rounds, "mode": mode,
                    "key_digest": ui.key_digest(key)}
            except Exception:
                log.exception("encryption failed")
                st.error("Something went wrong while encrypting this image.")

    saved = st.session_state.get("encrypt")
    if saved:
        result = saved["result"]
        st.divider()
        st.caption(f"Result for {saved['name']}  |  {saved['rounds']} round(s), {saved['mode']} mode")
        settings_note(saved, rounds, mode, key)
        columns = st.columns(3, gap="medium")
        show(columns[0], result.original, "Original")
        show(columns[1], result.scrambled, "Scrambled (positions shuffled)", show_alpha=False)
        show(columns[2], result.encrypted, "Encrypted", show_alpha=False)
        if has_alpha(result.original):
            st.caption("The alpha (transparency) channel is encrypted too. "
                       "The previews of the scrambled and encrypted images show colour only.")
        st.download_button("Download encrypted PNG", ui.png_bytes(result.encrypted),
                           file_name=f"{saved['name']}_encrypted.png", mime="image/png")

# ---------------------------------------------------------------- decrypt tab
with tab_decrypt:
    upload = st.file_uploader("Choose an encrypted PNG", type=DECRYPT_TYPES,
                              key="decrypt_upload",
                              help="Use the PNG downloaded from the Encrypt tab. "
                                   "JPG would break the data.")
    encrypted = read_upload(upload, DECRYPT_TYPES) if upload else None
    if upload is None:
        st.info("Upload an encrypted PNG. You can download one from the Encrypt tab.")
    elif encrypted is not None:
        st.caption(f"{upload.name}  |  {ui.describe(encrypted)}")
    try_wrong = st.toggle("Try a wrong key (one character different)")

    if st.button("Decrypt", type="primary", disabled=encrypted is None or key == ""):
        with st.spinner("Decrypting..."):
            try:
                decrypted, _ = decrypt_cached(encrypted, key, rounds, mode)
                st.session_state["decrypt"] = {
                    "encrypted": encrypted, "decrypted": decrypted, "key": key,
                    "name": Path(upload.name).stem.removesuffix("_encrypted"),
                    "rounds": rounds, "mode": mode, "key_digest": ui.key_digest(key)}
            except Exception:
                log.exception("decryption failed")
                st.error("Something went wrong while decrypting this image.")

    saved = st.session_state.get("decrypt")
    if saved:
        st.divider()
        st.caption(f"Result for {saved['name']}  |  {saved['rounds']} round(s), {saved['mode']} mode")
        settings_note(saved, rounds, mode, key)
        columns = st.columns(3 if try_wrong else 2, gap="medium")
        show(columns[0], saved["encrypted"], "Encrypted", show_alpha=False)
        show(columns[1], saved["decrypted"], "Decrypted (correct key)")
        if try_wrong:
            try:
                wrong, _ = decrypt_cached(saved["encrypted"], ui.wrong_key(saved["key"]),
                                          saved["rounds"], saved["mode"])
                show(columns[2], wrong, "Decrypted (key with one character changed)",
                     show_alpha=False)
            except Exception:
                log.exception("wrong-key decryption failed")
                st.error("The wrong-key example could not be created.")
            st.caption("A single changed character gives a completely different result.")
        st.download_button("Download decrypted PNG", ui.png_bytes(saved["decrypted"]),
                           file_name=f"{saved['name']}_decrypted.png", mime="image/png")

# ---------------------------------------------------------------- analysis tab
with tab_analysis:
    saved = st.session_state.get("encrypt")
    if not saved:
        st.info("Encrypt an image first. The measurements appear here.")
    else:
        result = saved["result"]
        st.caption(f"{saved['name']}  |  {ui.describe(result.original)}  |  "
                   f"{saved['rounds']} round(s), {saved['mode']} mode")

        top = st.columns(3, gap="medium")
        with top[0].container(border=True):
            st.metric("MSE (correct key)", f"{result.mse:g}")
            st.caption("0 = identical to the original.")
        with top[1].container(border=True):
            st.metric("Entropy, original", f"{ui.fmt(result.entropy_original)} bits")
            st.caption("Lower means more predictable.")
        with top[2].container(border=True):
            st.metric("Entropy, encrypted", f"{ui.fmt(result.entropy_encrypted)} bits")
            st.caption("The maximum is 8 bits.")

        middle = st.columns(3, gap="medium")
        for column, label, value, note in (
                (middle[0], "NPCR", f"{ui.fmt(result.npcr, 2)} %", "Key changed by one character."),
                (middle[1], "UACI", f"{ui.fmt(result.uaci, 2)} %", "Key changed by one character."),
                (middle[2], "Encrypt / decrypt time",
                 f"{ui.fmt(result.encrypt_ms, 1)} / {ui.fmt(result.decrypt_ms, 1)} ms",
                 "Average of 3 runs.")):
            with column.container(border=True):
                st.metric(label, value)
                st.caption(note)

        with st.container(border=True):
            st.markdown("**Correlation of neighbouring pixels**")
            st.dataframe(
                [{"Direction": name,
                  "Original": ui.fmt(result.corr_original[d]),
                  "Encrypted": ui.fmt(result.corr_encrypted[d])}
                 for d, name in (("h", "Horizontal"), ("v", "Vertical"), ("d", "Diagonal"))],
                hide_index=True, width="stretch")
            st.caption("Close to 1 means neighbours look alike. Close to 0 means no pattern is left.")

        with st.container(border=True):
            st.markdown("**Histograms**")
            st.image(result.histogram_png, width="stretch")

        st.download_button("Download results as CSV",
                           ui.results_csv(result, saved["rounds"], saved["mode"]),
                           file_name=f"{saved['name']}_results.csv", mime="text/csv")

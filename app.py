
import streamlit as st
import time
from PIL import Image
from google import genai
from google.genai import types
from google.genai import errors

# Page settings
st.set_page_config(
    page_title="SnapKnow AI",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 SnapKnow AI")
st.subheader("Take a picture. Discover everything about it!")
st.write("Understand food, electronics, plants and everyday objects.")

st.divider()

# Image selection
option = st.radio(
    "Choose how to add an image:",
    ["Upload Image", "Take a Photo"],
    horizontal=True
)

if option == "Upload Image":
    image_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "webp"]
    )
else:
    image_file = st.camera_input("Take a picture")

if image_file is not None:

    image = Image.open(image_file).convert("RGB")

    st.image(
        image,
        caption="Your selected image",
        use_container_width=True
    )

    category = st.selectbox(
        "Choose information category:",
        [
            "Tell me everything",
            "Food and Ingredients",
            "Mobile Phones and Electronics",
            "Plants and Nature",
            "Clothing and Fashion",
            "Other Objects"
        ]
    )

    question = st.text_input(
        "Ask a specific question:",
        placeholder="Example: What is its price in India?"
    )

    if st.button("✨ Discover This Object", type="primary"):

        try:
            api_key = st.secrets["GEMINI_API_KEY"]
            client = genai.Client(api_key=api_key)

            prompt = f"""
You are SnapKnow AI, an accurate image analysis assistant.

Analyse the uploaded image.

Selected category: {category}
User question: {question if question else "Tell me everything about this object."}

Organise your answer into:

1. Object Identification
2. Brand and Exact Model
3. Main Features and Purpose
4. Specifications and Important Details
5. Ingredients or Materials
6. Advantages and Disadvantages
7. History and Interesting Facts
8. Price Information
9. User Question Answer

ACCURACY RULES:
- Do not invent product models, ingredients or specifications.
- Clearly distinguish visible evidence from general knowledge.
- Never claim authenticity based only on appearance.
- Never invent current prices or shopping links.
- If the exact model is unclear, say so.
- Do not claim to have performed a live web search.

SAFETY RULES:
- Do not prescribe medicine doses or treatment.
- Do not invent medical benefits.
- For food, mention allergens only when supported by
  readable packaging or reliable product information.

EVIDENCE:
Classify important details as:
1. Visible Evidence
2. General Knowledge
3. Unverified Information

End with:

### Identification Confidence
- Object identification: High / Medium / Low
- Brand identification: High / Medium / Low
- Exact model identification: High / Medium / Low

Explain the confidence levels briefly.
Use simple English and clear headings.
"""

            with st.spinner("🔍 SnapKnow AI is analysing your image..."):

                image_part = types.Part.from_bytes(
                    data=image_file.getvalue(),
                    mime_type=image_file.type
                )

                response = None

                # Retry temporary server errors
                for attempt in range(3):
                    try:
                        response = client.models.generate_content(
                            model="gemini-3.8-flash",
                            contents=[prompt, image_part]
                        )
                        break

                    except errors.ServerError:
                        if attempt == 2:
                            raise

                        st.warning(
                            f"Gemini is busy. Retrying "
                            f"({attempt + 2}/3)..."
                        )

                        time.sleep(2 ** (attempt + 1))

                if response is not None:
                    st.divider()
                    st.markdown("## 📚 SnapKnow AI Results")
                    st.markdown(response.text)

        except KeyError:
            st.error(
                "Gemini API key is missing. "
                "Check .streamlit/secrets.toml."
            )

        except errors.ClientError as error:
            st.error(f"API request failed: {error}")

        except Exception as error:
            st.error(f"Analysis failed: {error}")

else:
    st.info("Upload an image or take a photo to begin.")

st.divider()
st.caption("SnapKnow AI | Powered by Artificial Intelligence")

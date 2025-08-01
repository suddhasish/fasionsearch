import streamlit as st
from scripts.rag_pipeline import fashion_query

# Page config
st.set_page_config(page_title="🛍️ Fashion Search AI", layout="centered")

# Title
st.title("👗 Fashion Search Assistant")
st.markdown("Ask anything like *red kurta with embroidery*, *black leather shoes for men*, or *cotton saree under ₹1000*.")

# Query input
query = st.text_input("🔍 Enter your fashion query:")

# Top-K slider
top_k = st.slider("📌 Number of similar products to consider", min_value=1, max_value=10, value=3)

# On search
if st.button("Search"):
    if not query.strip():
        st.warning("⚠️ Please enter a valid query.")
    else:
        with st.spinner("Searching..."):
            docs, response = fashion_query(query, top_k=top_k)

        if not docs:
            st.info("🤷 No similar products found.")
        else:
            st.subheader("🔎 Top Retrieved Descriptions")
            for i, doc in enumerate(docs, 1):
                st.markdown(f"**{i}.** {doc}")

            st.subheader("✨ Final Recommendation")
            st.markdown(response)

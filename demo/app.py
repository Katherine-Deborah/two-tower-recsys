"""
Live demo for the Two-Tower MovieLens recommender.
Full training/eval code: https://github.com/Katherine-Deborah/recommendation-system
"""

import random

import gradio as gr

from src.inference import load_model_and_mappings, load_user_history, recommend, similar_items

MODEL_PATH = "artifacts/models/two-tower-v1.pt"
MAPPINGS_PATH = "artifacts/mappings/two-tower-v1_mappings.json"
HISTORY_PATH = "artifacts/mappings/two-tower-v1_history.parquet"

model, mappings, all_item_embeddings = load_model_and_mappings(MODEL_PATH, MAPPINGS_PATH)
user2id = mappings["user2id"]
item2id = mappings["item2id"]
id2item = {v: k for k, v in item2id.items()}
item_titles = mappings["item_titles"]
popular_items = mappings["popular_items"]
user_history = load_user_history(HISTORY_PATH)

title2id = {title: item_id for item_id, title in item_titles.items()}
movie_choices = sorted(title2id.keys())
sample_user_ids = random.sample(list(user2id.keys()), 5)

POPULARITY_NOTE = (
    "⚠️ Unrecognised user ID — falling back to the most popular movies "
    "(this is the same `popularity_fallback` cold-start strategy the API uses)."
)


def _rows(results: list[dict]) -> list[list]:
    return [
        [r["rank"], r.get("title") or r["item_id"], "—" if r["score"] != r["score"] else round(r["score"], 4)]
        for r in results
    ]


def get_recommendations(user_id: str, top_k: int, exclude_seen: bool):
    user_id = (user_id or "").strip()
    if user_id not in user2id:
        top_ids = popular_items[: int(top_k)]
        results = [
            {"rank": i + 1, "item_id": iid, "score": float("nan"), "title": item_titles.get(iid)}
            for i, iid in enumerate(top_ids)
        ]
        return _rows(results), POPULARITY_NOTE

    exclude = None
    if exclude_seen:
        exclude = user_history.get(user2id[user_id], [])

    results = recommend(
        user_id=user_id,
        model=model,
        user2id=user2id,
        id2item=id2item,
        all_item_embeddings=all_item_embeddings,
        top_k=int(top_k),
        exclude_items=exclude,
        item_titles=item_titles,
    )
    return _rows(results), f"Personalised recommendations for user `{user_id}`."


def get_similar(movie_title: str, top_k: int):
    if not movie_title or movie_title not in title2id:
        return [], "Pick a movie from the dropdown."
    item_id = title2id[movie_title]
    results = similar_items(
        item_id=item_id,
        item2id=item2id,
        id2item=id2item,
        all_item_embeddings=all_item_embeddings,
        top_k=int(top_k),
        item_titles=item_titles,
    )
    return _rows(results), f"Movies most similar to **{movie_title}** by embedding cosine similarity."


with gr.Blocks(title="Two-Tower MovieLens Recommender") as demo:
    gr.Markdown(
        f"""
        # 🎬 Two-Tower MovieLens Recommender

        Retrieval model trained from scratch on **MovieLens 25M** (160,770 users, 19,935 movies,
        12.1M implicit-feedback interactions). Sampled-softmax loss with in-batch negatives
        (logQ-corrected), learnable temperature, and multi-hot genre features in the item tower.
        Test HR@10 = **0.0883** — beats both the popularity baseline (0.0474) and ALS matrix
        factorisation (0.0856); see the
        [README](https://github.com/Katherine-Deborah/recommendation-system) for the full
        results writeup and the training bugs diagnosed along the way.

        Try a sample user ID: `{"`, `".join(sample_user_ids)}`
        """
    )

    with gr.Tab("Recommend for a user"):
        with gr.Row():
            user_input = gr.Textbox(label="User ID", placeholder="e.g. 42")
            top_k_1 = gr.Slider(1, 20, value=10, step=1, label="Top K")
            exclude_seen = gr.Checkbox(value=True, label="Exclude already-seen movies")
        recommend_btn = gr.Button("Get Recommendations", variant="primary")
        note_1 = gr.Markdown()
        table_1 = gr.Dataframe(headers=["Rank", "Title", "Score"], label="Recommendations")
        recommend_btn.click(
            get_recommendations, [user_input, top_k_1, exclude_seen], [table_1, note_1]
        )

    with gr.Tab("Find similar movies"):
        with gr.Row():
            movie_input = gr.Dropdown(choices=movie_choices, label="Movie", filterable=True)
            top_k_2 = gr.Slider(1, 20, value=10, step=1, label="Top K")
        similar_btn = gr.Button("Find Similar", variant="primary")
        note_2 = gr.Markdown()
        table_2 = gr.Dataframe(headers=["Rank", "Title", "Cosine similarity"], label="Similar movies")
        similar_btn.click(get_similar, [movie_input, top_k_2], [table_2, note_2])

if __name__ == "__main__":
    demo.launch()

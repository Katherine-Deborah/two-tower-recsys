"""
Live demo for the Two-Tower MovieLens recommender.
Full training/eval code: https://github.com/Katherine-Deborah/two-tower-recsys
"""

import random

import gradio as gr
import spaces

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
all_user_ids = list(user2id.keys())

POPULARITY_NOTE = (
    "Unknown user ID, so these are the most popular movies."
)


def _rows(results: list[dict]):
    rows = [
        [r["rank"], r.get("title") or r["item_id"], "—" if r["score"] != r["score"] else round(r["score"], 4)]
        for r in results
    ]
    return gr.update(value=rows, visible=True)  # tables start hidden


def random_user_id() -> str:
    return random.choice(all_user_ids)


@spaces.GPU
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
    return _rows(results), f"Recommendations for user `{user_id}`."


@spaces.GPU
def get_similar(movie_title: str, top_k: int):
    if movie_title not in title2id:
        return [], "Pick a movie from the list."
    item_id = title2id[movie_title]
    results = similar_items(
        item_id=item_id,
        item2id=item2id,
        id2item=id2item,
        all_item_embeddings=all_item_embeddings,
        top_k=int(top_k),
        item_titles=item_titles,
        item_genres=model.item_features,
    )
    return _rows(results), f"Movies similar to **{movie_title}** that share its genres."


with gr.Blocks(
    title="Movie Recommender",
    theme=gr.themes.Base(primary_hue="blue", neutral_hue="slate"),
    css="footer {display: none !important} .gradio-container {max-width: 800px !important}",
) as demo:
    gr.Markdown(
        "## Movie Recommender\n"
        "A two-tower model trained on MovieLens 25M. "
        "[Code and results](https://github.com/Katherine-Deborah/two-tower-recsys)"
    )

    with gr.Tab("Recommend for a user"):
        gr.Markdown("Users are anonymised IDs from the MovieLens dataset.")
        with gr.Row():
            user_input = gr.Textbox(label="User ID", placeholder="e.g. 42")
            top_k_1 = gr.Slider(1, 20, value=10, step=1, label="Number of results")
            exclude_seen = gr.Checkbox(value=True, label="Hide watched movies")
        with gr.Row():
            recommend_btn = gr.Button("Recommend", variant="primary")
            surprise_btn = gr.Button("Random user")
        note_1 = gr.Markdown()
        table_1 = gr.Dataframe(headers=["Rank", "Title", "Score"], label="Recommendations", visible=False)
        recommend_btn.click(
            get_recommendations, [user_input, top_k_1, exclude_seen], [table_1, note_1]
        )
        surprise_btn.click(random_user_id, None, user_input).then(
            get_recommendations, [user_input, top_k_1, exclude_seen], [table_1, note_1]
        )

    with gr.Tab("Find similar movies"):
        with gr.Row():
            movie_input = gr.Dropdown(
                choices=movie_choices,
                label="Movie (type to search)",
                filterable=True,
            )
            top_k_2 = gr.Slider(1, 20, value=10, step=1, label="Number of results")
        similar_btn = gr.Button("Find similar", variant="primary")
        note_2 = gr.Markdown()
        table_2 = gr.Dataframe(headers=["Rank", "Title", "Cosine similarity"], label="Similar movies", visible=False)
        similar_btn.click(get_similar, [movie_input, top_k_2], [table_2, note_2])

if __name__ == "__main__":
    demo.launch()

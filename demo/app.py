"""
Live demo for the Two-Tower MovieLens recommender.
Full training/eval code: https://github.com/Katherine-Deborah/two-tower-recsys
"""

import difflib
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
    "⚠️ Unrecognised user ID — falling back to the most popular movies "
    "(this is the same `popularity_fallback` cold-start strategy the API uses)."
)


def _rows(results: list[dict]) -> list[list]:
    return [
        [r["rank"], r.get("title") or r["item_id"], "—" if r["score"] != r["score"] else round(r["score"], 4)]
        for r in results
    ]


def _watched_summary(user_id: str, k: int = 5) -> str:
    """A short, human-readable sample of what this user actually watched in training data."""
    item_idxs = user_history.get(user2id[user_id], [])
    if not item_idxs:
        return ""
    sample = random.sample(item_idxs, min(k, len(item_idxs)))
    titles = [item_titles.get(id2item[i], id2item[i]) for i in sample]
    extra = len(item_idxs) - len(titles)
    tail = f", and {extra} more" if extra > 0 else ""
    return f"has watched **{len(item_idxs)}** movies in the training set, including {', '.join(titles)}{tail}"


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
    summary = _watched_summary(user_id)
    note = f"User `{user_id}` {summary} → here's what the model recommends next:" if summary else (
        f"Recommendations for user `{user_id}`."
    )
    return _rows(results), note


def _resolve_movie(query: str) -> tuple[str | None, str | None]:
    """
    Resolve typed or selected text to an exact movie title.

    Tries an exact match, then case-insensitive, then substring, then fuzzy
    spelling — so a free-typed title doesn't have to exactly match the dropdown.
    Returns (resolved_title, error_message); exactly one is None.
    """
    query = (query or "").strip()
    if not query:
        return None, "Type or pick a movie title."
    if query in title2id:
        return query, None

    lower_query = query.lower()
    exact_ci = [t for t in movie_choices if t.lower() == lower_query]
    if exact_ci:
        return exact_ci[0], None

    substring_matches = [t for t in movie_choices if lower_query in t.lower()]
    if len(substring_matches) == 1:
        return substring_matches[0], None
    if substring_matches:
        shown = ", ".join(substring_matches[:5])
        more = f" (+{len(substring_matches) - 5} more)" if len(substring_matches) > 5 else ""
        return None, f'Multiple movies match "{query}" — be more specific: {shown}{more}'

    close = difflib.get_close_matches(query, movie_choices, n=5, cutoff=0.6)
    if close:
        return None, f'No exact match for "{query}". Did you mean: {", ".join(close)}?'
    return None, f'No movie found matching "{query}".'


@spaces.GPU
def get_similar(movie_title: str, top_k: int):
    resolved, error = _resolve_movie(movie_title)
    if resolved is None:
        return [], error
    item_id = title2id[resolved]
    results = similar_items(
        item_id=item_id,
        item2id=item2id,
        id2item=id2item,
        all_item_embeddings=all_item_embeddings,
        top_k=int(top_k),
        item_titles=item_titles,
    )
    return _rows(results), f"Movies most similar to **{resolved}** by embedding cosine similarity."


with gr.Blocks(title="Two-Tower MovieLens Recommender") as demo:
    gr.Markdown(
        """
        # 🎬 Two-Tower MovieLens Recommender

        Retrieval model trained from scratch on **MovieLens 25M** (160,770 users, 19,935 movies,
        12.1M implicit-feedback interactions). Sampled-softmax loss with in-batch negatives
        (logQ-corrected), learnable temperature, multi-hot genre features in the item tower,
        and a user tower that also sees the user's last 20 watched movies.
        Test HR@10 = **0.1409** — beats both the popularity baseline (0.0474) and ALS matrix
        factorisation (0.0856); see the
        [README](https://github.com/Katherine-Deborah/two-tower-recsys) for the full
        results writeup and the training bugs diagnosed along the way.
        """
    )

    with gr.Tab("Recommend for a user"):
        gr.Markdown(
            "This tab replays retrieval for **real, anonymised MovieLens users from the "
            "training set** — it's not a live \"tell us your taste\" demo, it's the same "
            "user embeddings the model was evaluated on. Don't have a user ID handy? "
            "Hit **🎲 Surprise me** for a random one."
        )
        with gr.Row():
            user_input = gr.Textbox(label="User ID", placeholder="e.g. 42")
            top_k_1 = gr.Slider(1, 20, value=10, step=1, label="Top K")
            exclude_seen = gr.Checkbox(value=True, label="Exclude already-seen movies")
        with gr.Row():
            recommend_btn = gr.Button("Get Recommendations", variant="primary")
            surprise_btn = gr.Button("🎲 Surprise me")
        note_1 = gr.Markdown()
        table_1 = gr.Dataframe(headers=["Rank", "Title", "Score"], label="Recommendations")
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
                label="Movie (type to search, or enter your own title)",
                filterable=True,
                allow_custom_value=True,
            )
            top_k_2 = gr.Slider(1, 20, value=10, step=1, label="Top K")
        similar_btn = gr.Button("Find Similar", variant="primary")
        note_2 = gr.Markdown()
        table_2 = gr.Dataframe(headers=["Rank", "Title", "Cosine similarity"], label="Similar movies")
        similar_btn.click(get_similar, [movie_input, top_k_2], [table_2, note_2])

if __name__ == "__main__":
    demo.launch()

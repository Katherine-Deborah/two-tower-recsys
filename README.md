# Two Tower Movie Recommender

Suggests movies a user will want to watch next. Trained on MovieLens 25M (160,770 users,
19,935 movies).

[![CI](https://github.com/Katherine-Deborah/two-tower-recsys/actions/workflows/ci.yml/badge.svg)](https://github.com/Katherine-Deborah/two-tower-recsys/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**[Try the live demo](https://huggingface.co/spaces/ahohpotato/two-tower-recsys)**: pick a user and get recommendations, or find movies similar to one you like.

## How it works

Two small neural networks ("towers") turn a user and a movie into lists of numbers. The
closer a user's numbers are to a movie's numbers, the better the match.

- The **movie tower** looks at the movie and its genres.
- The **user tower** looks at the user and the last 20 movies they watched. This was the
  biggest improvement.

The "similar movies" lookup also applies a simple rule on top of the model: a result must
share enough genres with the movie you picked.

## Results

How often the movie a user watched next appears in their top 10 recommendations
(HR@10, higher is better). Each user's most recent movie is held out for testing.

| Model | HR@10 |
|-------|-------|
| Most popular movies | 0.047 |
| ALS (a standard recommender, tuned on validation data) | 0.093 |
| **This model** | **0.141** |

The model scores 52% above tuned ALS. This is a single training run. See [docs/design-decisions.md](docs/design-decisions.md)
for how the model improved step by step, and [BUILD_LOG.md](BUILD_LOG.md) for the full history.

## Run it

```bash
git clone https://github.com/Katherine-Deborah/two-tower-recsys
cd two-tower-recsys
python3.12 -m venv .venv && source .venv/bin/activate
make install
make data     # download MovieLens 25M (~250MB)
make train    # train the model (takes a while)
make serve    # API docs at http://localhost:8000/docs
```

Ask the API for recommendations:

```bash
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" -d '{"user_id": "42", "top_k": 5}'
```

Users the model hasn't seen get the most popular movies instead of an error.

Prefer Docker? After training, `docker-compose up --build` starts the API plus MLflow, Prometheus and Grafana.

## Folders

- `src/`: data, model, training and evaluation code
- `api/`: the web API
- `demo/`: the Hugging Face demo (run `make demo` before uploading it)
- `docs/`: design decisions and detailed results
- `tests/`: automated tests

## License

MIT

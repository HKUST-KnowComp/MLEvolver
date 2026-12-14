"""Chance-level seed for tweet-sentiment-extraction: answer every tweet with the whole tweet.

Ignores the sentiment label. The selected text is always a span of the tweet, so returning
the entire tweet is the do-nothing answer; its Jaccard score is the competition's chance
level. Ids come from sample_submission.csv, the text from test.csv.
"""

from pathlib import Path

import pandas as pd

PUBLIC = Path("../data/competitions/tweet-sentiment-extraction/public")


def main() -> None:
    test = pd.read_csv(PUBLIC / "test.csv", keep_default_na=False)
    whole_tweet = dict(zip(test["textID"], test["text"]))
    submission = pd.read_csv(PUBLIC / "sample_submission.csv", keep_default_na=False)
    submission["selected_text"] = submission["textID"].map(whole_tweet).fillna("")
    submission.to_csv("submission.csv", index=False)
    print(f"answered all {len(submission)} tweets with the whole tweet")


if __name__ == "__main__":
    main()

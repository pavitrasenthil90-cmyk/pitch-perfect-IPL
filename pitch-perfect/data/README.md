# Data

This folder stores the IPL datasets. They are **not included** in the repository due to file size.

## Download Instructions

1. Go to: https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset
2. Click **Download**
3. Extract and place the following two files here:

```
data/
├── matches.csv        # 952 rows × 18 columns — one row per IPL match
└── deliveries.csv     # 200,000+ rows × 21 columns — one row per ball bowled
```

## matches.csv — Column Reference

| Column | Description |
|--------|-------------|
| match_id | Unique identifier for each match |
| season | IPL season year |
| city / venue | Location where match was played |
| team1 / team2 | Competing teams |
| toss_winner / toss_decision | Toss outcome and bat/field choice |
| winner | Match-winning team (target variable) |
| win_by_runs / win_by_wickets | Margin of victory |
| player_of_match | Best performer award |

## deliveries.csv — Column Reference

| Column | Description |
|--------|-------------|
| match_id | Links to matches.csv |
| inning | 1st or 2nd innings |
| batting_team / bowling_team | Teams involved |
| batsman / bowler | Player names |
| batsman_runs / total_runs | Runs scored off the delivery |
| is_wicket / dismissal_kind | Whether a wicket fell and how |
| over / ball | Over and ball number |

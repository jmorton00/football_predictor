from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report
import scipy.stats as stats

import pandas as pd
import numpy as np

def read_csv():
    # Read a CSV file into a DataFrame
    # urls = [
    #     "https://football-data.co.uk/mmz4281/2425/E0.csv",
    #     "https://football-data.co.uk/mmz4281/2324/E0.csv",
    #     "https://football-data.co.uk/mmz4281/2223/E0.csv"
    # ]

    urls = [
        "22-23-pl.csv",
        "23-24-pl.csv",
        "24-25-pl.csv"
    ]

    dataframes = []

    for url in urls:
        df = pd.read_csv(url)
        dataframes.append(df)

    # Concatenate all DataFrames into one
    combined_df = pd.concat(dataframes, ignore_index=True)
    combined_df.drop(combined_df.columns[24:], axis=1, inplace=True)  # Drop columns after the 24th

    return combined_df

def ensure_df_correct(df):
    # Check if any values are wrong in the row
    if df.isnull().values.any():
        raise ValueError("DataFrame contains null values.")
    
    df['Date'] = pd.to_datetime(df['Date'], dayfirst = True)
    df['HomeTeam'] = df['HomeTeam'].str.strip().str.lower()
    df['AwayTeam'] = df['AwayTeam'].str.strip().str.lower()

    # Try update any rows that are necessary
    for idx, row in df.iterrows():
        fthg = int(row['FTHG'])
        ftag = int(row['FTAG'])

        if fthg > ftag:
            ftr = "H"
        elif fthg < ftag:
            ftr = "A"
        else:
            ftr = "D"

        if row['FTR'] != ftr:
            df.at[idx, 'FTR'] = ftr
            print(f"Changed value at idx: {idx}")

    # Adds a numeric version of FTR, 0 = A, 1 = D, 2 = H
    le = LabelEncoder()
    df['FTR'] = le.fit_transform(df['FTR'])
    df['HTR'] = le.fit_transform(df['HTR'])

    # Remove Referee
    df = df.drop('Referee', axis=1)
    df = df.drop('Div', axis=1)

    return df
            
def random_forest_from_csv(df):
    
    X = df[['HS', 'AS', 'HST', 'AST', 
        'HF', 'AF', 'HC', 'AC', 'HY', 'AY', 'HR', 'AR']]
    
    Y = df['FTR']

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=9)

    rf = RandomForestClassifier(n_estimators=500, random_state=9)

    rf.fit(X_train, Y_train)

    Y_pred = rf.predict(X_test)

    print(classification_report(Y_test, Y_pred))

def logistic_regression_from_csv(df):

    X = df[['HS', 'AS', 'HST', 'AST', 
        'HF', 'AF', 'HC', 'AC', 'HY', 'AY', 'HR', 'AR']]

    le = LabelEncoder()
    Y = le.fit_transform(df['FTR'])

    model = LogisticRegression(max_iter=1000)
    model.fit(X,Y)

    df_predictor = df.copy()
    df_predictor['predicted_FTR'] = le.inverse_transform(model.predict(X))
    
    print(df_predictor.head())
    print(f"Accuracy: {accuracy_score(df_predictor['FTR'], df_predictor['predicted_FTR'])}")
    print(f"Number of home wins: {(df_predictor['FTR'] == 2).sum()}, Number of predicted home wins: {(df_predictor['predicted_FTR'] == 2).sum()}")
    print(f"Number of away wins: {(df_predictor['FTR'] == 0).sum()}, Number of predicted away wins: {(df_predictor['predicted_FTR'] == 0).sum()}")
    print(f"Number of draws: {(df_predictor['FTR'] == 1).sum()}, Number of predicted draws: {(df_predictor['predicted_FTR'] == 1).sum()}")
    print("\n")

def add_better_features(df):

    # Calculate Goals for and against in last 5 matches
    df = df.sort_values('Date')

    # Prepare a DataFrame with each team and their goals scored/conceded per match:
    home = df[['Date', 'HomeTeam', 'FTHG', 'FTAG']].rename(columns={
        'HomeTeam': 'Team', 'FTHG': 'GoalsFor', 'FTAG': 'GoalsAgainst'
    })
    away = df[['Date', 'AwayTeam', 'FTAG', 'FTHG']].rename(columns={
        'AwayTeam': 'Team', 'FTAG': 'GoalsFor', 'FTHG': 'GoalsAgainst'
    })

    team_matches = pd.concat([home, away]).sort_values(['Team', 'Date'])

    # Now calculate rolling means for each team:
    team_matches['GF5'] = team_matches.groupby('Team')['GoalsFor'].transform(lambda x: x.shift().rolling(5, min_periods=1).mean())
    team_matches['GA5'] = team_matches.groupby('Team')['GoalsAgainst'].transform(lambda x: x.shift().rolling(5, min_periods=1).mean())

    # Merge for Home Team rolling stats
    df = df.merge(
        team_matches[['Date', 'Team', 'GF5', 'GA5']].rename(columns={
            'Team': 'HomeTeam',
            'GF5': 'HGF5',
            'GA5': 'HGA5'
        }),
        on=['Date', 'HomeTeam'],
        how='left'
    )

    # Merge for Away Team rolling stats
    df = df.merge(
        team_matches[['Date', 'Team', 'GF5', 'GA5']].rename(columns={
            'Team': 'AwayTeam',
            'GF5': 'AGF5',
            'GA5': 'AGA5'
        }),
        on=['Date', 'AwayTeam'],
        how='left'
    )

    df.fillna({'HGF5':0}, inplace=True)
    df.fillna({'HGA5':0}, inplace=True)
    df.fillna({'AGF5':0}, inplace=True)
    df.fillna({'AGA5':0}, inplace=True)

    def add_h2h_to_df(df):
        df = df.copy()
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date').reset_index(drop=True)

        # Make unordered pair keys (T1 <= T2 lexicographically)
        pair_cols = df[['HomeTeam', 'AwayTeam']].apply(lambda r: sorted([r['HomeTeam'], r['AwayTeam']]), axis=1)
        df['T1'] = pair_cols.apply(lambda x: x[0])
        df['T2'] = pair_cols.apply(lambda x: x[1])

        # Basic win flags (according to your FTR encoding: 2 = home win, 0 = away win)
        df['HomeWin'] = (df['FTR'] == 2).astype(int)
        df['AwayWin'] = (df['FTR'] == 0).astype(int)

        # For each match, mark which member of the unordered pair actually won:
        df['Win_T1'] = 0
        df['Win_T2'] = 0

        # If the home team is T1 and home won -> Win_T1 = 1
        mask = (df['HomeTeam'] == df['T1']) & (df['HomeWin'] == 1)
        df.loc[mask, 'Win_T1'] = 1
        mask = (df['HomeTeam'] == df['T2']) & (df['HomeWin'] == 1)
        df.loc[mask, 'Win_T2'] = 1

        # If the away team is T1 and away won -> Win_T1 = 1
        mask = (df['AwayTeam'] == df['T1']) & (df['AwayWin'] == 1)
        df.loc[mask, 'Win_T1'] = 1
        mask = (df['AwayTeam'] == df['T2']) & (df['AwayWin'] == 1)
        df.loc[mask, 'Win_T2'] = 1

        # Cumulative prior wins per unordered pair (shift by 1 to exclude current match)
        df['CumWins_T1'] = df.groupby(['T1', 'T2'])['Win_T1'] \
                            .transform(lambda s: s.cumsum().shift(1).fillna(0).astype(int))
        df['CumWins_T2'] = df.groupby(['T1', 'T2'])['Win_T2'] \
                            .transform(lambda s: s.cumsum().shift(1).fillna(0).astype(int))

        # Total previous head-to-head matches between the pair
        df['H2H_Matches'] = df.groupby(['T1', 'T2']).cumcount()

        # Map cumulative wins back to the current row's home/away teams
        df['CumHomeWins'] = np.where(df['HomeTeam'] == df['T1'], df['CumWins_T1'], df['CumWins_T2'])
        df['CumAwayWins'] = np.where(df['AwayTeam'] == df['T1'], df['CumWins_T1'], df['CumWins_T2'])

        # H2H score (home prior wins - away prior wins)
        df['H2H_Score'] = df['CumHomeWins'] - df['CumAwayWins']

        # drop helper cols if you like
        df = df.drop(columns=['T1','T2','HomeWin','AwayWin','Win_T1','Win_T2','CumWins_T1','CumWins_T2'])

        return df

    df = add_h2h_to_df(df)
    
    df['Home_Advantage'] = 1

    # Team strength (avg goals - avg conceded)

    avg_goals_scored_home = df.groupby('HomeTeam')['FTHG'].transform(lambda x: x.shift().rolling(5).mean())
    avg_goals_conceded_home = df.groupby('HomeTeam')['FTAG'].transform(lambda x: x.shift().rolling(5).mean())

    df['HStr'] = (avg_goals_scored_home - avg_goals_conceded_home)

    avg_goals_scored_away = df.groupby('AwayTeam')['FTAG'].transform(lambda x: x.shift().rolling(5).mean())
    avg_goals_conceded_away = df.groupby('AwayTeam')['FTHG'].transform(lambda x: x.shift().rolling(5).mean())

    df['AStr'] = (avg_goals_scored_away - avg_goals_conceded_away)

    df.fillna({'HStr': 0}, inplace=True)
    df.fillna({'AStr': 0}, inplace=True)

    home_df = df[['Date', 'HomeTeam', 'AwayTeam', 'HStr']].rename(
    columns={'HomeTeam': 'Team', 'AwayTeam': 'Opponent', 'HStr': 'TeamStrength'}
    )
    away_df = df[['Date', 'AwayTeam', 'HomeTeam', 'AStr']].rename(
        columns={'AwayTeam': 'Team', 'HomeTeam': 'Opponent', 'AStr': 'TeamStrength'}
    )

    team_games = pd.concat([home_df, away_df]).sort_values(['Team', 'Date'])

    # For each team game, get the strength of the opponent
    team_games = team_games.merge(
        team_games[['Team', 'Date', 'TeamStrength']].rename(
            columns={'Team': 'Opponent', 'TeamStrength': 'OpponentStrength'}
        ),
        on=['Opponent', 'Date'],
        how='left'
    )

    # Now for each row (game), calculate rolling mean of opponent strength over last 5 games *before* current date
    team_games['OpponentStrength_Last5'] = (
        team_games.groupby('Team')['OpponentStrength'].shift().rolling(5).mean()
    )

    # Now you can merge these back into the main df to get, for example, the home team's recent opponents strength
    home_opponent_strength = team_games[team_games['Team'].isin(df['HomeTeam'])][
        ['Team', 'Date', 'OpponentStrength_Last5']
    ].rename(columns={'Team': 'HomeTeam', 'OpponentStrength_Last5': 'HOStr5'})

    away_opponent_strength = team_games[team_games['Team'].isin(df['AwayTeam'])][
        ['Team', 'Date', 'OpponentStrength_Last5']
    ].rename(columns={'Team': 'AwayTeam', 'OpponentStrength_Last5': 'AOStr5'})

    df = df.merge(home_opponent_strength, on=['HomeTeam', 'Date'], how='left')
    df = df.merge(away_opponent_strength, on=['AwayTeam', 'Date'], how='left')

    df.fillna({'HOStr5': 0}, inplace=True)
    df.fillna({'AOStr5': 0}, inplace=True)
    
    print(df)

    return df

def logistic_regression_from_process(df):

    X = df[['HS', 'AS', 'HST', 'AST', 
        'HF', 'AF', 'HC', 'AC', 'HY',
        'AY', 'HR', 'AR', 'HGF5', 'HGA5',
        'AGF5', 'AGA5', 'H2H_Score', 'Home_Advantage',
        'HStr', 'AStr', 'HOStr5', 'AOStr5']]

    le = LabelEncoder()
    Y = le.fit_transform(df['FTR'])

    model = LogisticRegression(max_iter=1000)
    model.fit(X,Y)

    df_predictor = df.copy()
    df_predictor['predicted_FTR'] = le.inverse_transform(model.predict(X))
    
    print(df_predictor.head())
    print(f"Accuracy: {accuracy_score(df_predictor['FTR'], df_predictor['predicted_FTR'])}")
    print(f"Number of home wins: {(df_predictor['FTR'] == 2).sum()}, Number of predicted home wins: {(df_predictor['predicted_FTR'] == 2).sum()}")
    print(f"Number of away wins: {(df_predictor['FTR'] == 0).sum()}, Number of predicted away wins: {(df_predictor['predicted_FTR'] == 0).sum()}")
    print(f"Number of draws: {(df_predictor['FTR'] == 1).sum()}, Number of predicted draws: {(df_predictor['predicted_FTR'] == 1).sum()}")
    print("\n")

def random_forest_from_process(df):
    
    X = df[['HS', 'AS', 'HST', 'AST', 
        'HF', 'AF', 'HC', 'AC', 'HY',
        'AY', 'HR', 'AR', 'HGF5', 'HGA5',
        'AGF5', 'AGA5', 'H2H_Score', 'Home_Advantage',
        'HStr', 'AStr', 'HOStr5', 'AOStr5']]
    
    Y = df['FTR']

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=9, stratify=Y)

    rf = RandomForestClassifier(n_estimators=500, random_state=9)

    param_dist = {
        'n_estimators': stats.randint(50, 300),
        'max_depth': [None, 10, 20, 30, 40, 50],
        'min_samples_split': stats.randint(2, 11),
        'min_samples_leaf': stats.randint(1, 5),
        'max_features': ['sqrt', 'log2', None]
    }

    random_search = RandomizedSearchCV(
        estimator=rf,
        param_distributions=param_dist,
        n_iter=50,           # Number of parameter settings to try
        cv=5,                # 5-fold cross-validation
        verbose=0,
        n_jobs=-1,           # Use all processors
        scoring='accuracy',
        random_state=42,
        error_score='raise'
    )

    random_search.fit(X_train, Y_train)

    print(f"Best hyperparameters: {random_search.best_params_}")

    best_rf = random_search.best_estimator_

    Y_pred = best_rf.predict(X_test)

    print(f"Test accuracy: {accuracy_score(Y_test, Y_pred):.4f}")
    print(classification_report(Y_test, Y_pred))

    return best_rf

def random_forest_future_games(training_df, test_df):

    X_train = training_df[['HGF5', 'HGA5', 'AGF5', 'AGA5', 'H2H_Score',
            'Home_Advantage', 'HStr', 'AStr', 'HOStr5', 'AOStr5']]
    
    Y_train = training_df['FTR']

    X_test = test_df[['HGF5', 'HGA5', 'AGF5', 'AGA5', 'H2H_Score',
            'Home_Advantage', 'HStr', 'AStr', 'HOStr5', 'AOStr5']]
    

    rf = RandomForestClassifier(n_estimators=500, random_state=9)

    param_dist = {
        'n_estimators': stats.randint(50, 300),
        'max_depth': [None, 10, 20, 30, 40, 50],
        'min_samples_split': stats.randint(2, 11),
        'min_samples_leaf': stats.randint(1, 5),
        'max_features': ['sqrt', 'log2', None]
    }

    random_search = RandomizedSearchCV(
        estimator=rf,
        param_distributions=param_dist,
        n_iter=50,           # Number of parameter settings to try
        cv=5,                # 5-fold cross-validation
        verbose=0,
        n_jobs=-1,           # Use all processors
        scoring='accuracy',
        random_state=42,
        error_score='raise'
    )

    random_search.fit(X_train, Y_train)

    print(f"Best hyperparameters: {random_search.best_params_}")

    best_rf = random_search.best_estimator_

    Y_pred = best_rf.predict(X_test)

    test_df['predicted_FTR'] = Y_pred

    print(test_df)

def prepare_future_game_features(historical_df, future_games_df):

    future_games_df['Date'] = pd.to_datetime(future_games_df['Date'], dayfirst = True)
    future_games_df['HomeTeam'] = future_games_df['HomeTeam'].str.strip().str.lower()
    future_games_df['AwayTeam'] = future_games_df['AwayTeam'].str.strip().str.lower()

    # Make sure dates are sorted and in datetime format
    historical_df['Date'] = pd.to_datetime(historical_df['Date'])
    future_games_df['Date'] = pd.to_datetime(future_games_df['Date'])

    # Prepare historical matches
    home = historical_df[['Date', 'HomeTeam', 'FTHG', 'FTAG']].rename(columns={
        'HomeTeam': 'Team', 'FTHG': 'GoalsFor', 'FTAG': 'GoalsAgainst'
    })
    away = historical_df[['Date', 'AwayTeam', 'FTAG', 'FTHG']].rename(columns={
        'AwayTeam': 'Team', 'FTAG': 'GoalsFor', 'FTHG': 'GoalsAgainst'
    })
    team_matches = pd.concat([home, away]).sort_values(['Team', 'Date'])

    # Calculate rolling means (shifted so they exclude current match)
    team_matches['GF5'] = team_matches.groupby('Team')['GoalsFor'] \
        .transform(lambda x: x.shift().rolling(5, min_periods=1).mean())
    team_matches['GA5'] = team_matches.groupby('Team')['GoalsAgainst'] \
        .transform(lambda x: x.shift().rolling(5, min_periods=1).mean())

    # Sort for merge_asof
    team_matches = team_matches.sort_values(['Team', 'Date'])
    # Keep only the columns needed for rolling averages
    team_matches_trimmed = team_matches[['Date', 'Team', 'GF5', 'GA5']]


    # Function to merge last available rolling stats before the fixture date
    def merge_last_stats(fixtures_df, stats_df, team_col, gf_col, ga_col):
        stats_df = stats_df.rename(columns={'Team': team_col, 'GF5': gf_col, 'GA5': ga_col})
        merged = pd.merge_asof(
            fixtures_df.sort_values('Date'),
            stats_df.sort_values('Date'),
            on='Date',
            by=team_col,
            direction='backward'  # Take the most recent past match
        )
        return merged

    # Merge for home and away separately
    future_games_df = merge_last_stats(future_games_df, team_matches_trimmed, 'HomeTeam', 'HGF5', 'HGA5')
    future_games_df = merge_last_stats(future_games_df, team_matches_trimmed, 'AwayTeam', 'AGF5', 'AGA5')

    # Fill NaNs with 0 for teams with no historical matches
    future_games_df[['HGF5', 'HGA5', 'AGF5', 'AGA5']] = future_games_df[['HGF5', 'HGA5', 'AGF5', 'AGA5']].fillna(0)


    def compute_h2h_from_history(df_past, df_future):
        df_past = df_past.copy()
        df_future = df_future.copy()

        # Ensure dates are datetime
        df_past['Date'] = pd.to_datetime(df_past['Date'])
        df_future['Date'] = pd.to_datetime(df_future['Date'])

        # Build unordered team pair keys
        def make_pair(df):
            pair = df[['HomeTeam', 'AwayTeam']].apply(lambda r: sorted([r['HomeTeam'], r['AwayTeam']]), axis=1)
            df['T1'] = pair.apply(lambda x: x[0])
            df['T2'] = pair.apply(lambda x: x[1])
            return df

        df_past = make_pair(df_past)
        df_future = make_pair(df_future)

        # Win flags for past matches
        df_past['HomeWin'] = (df_past['FTR'] == 2).astype(int)  # home win
        df_past['AwayWin'] = (df_past['FTR'] == 0).astype(int)  # away win

        # Which unordered pair member won
        df_past['Win_T1'] = np.where(
            ((df_past['HomeTeam'] == df_past['T1']) & (df_past['HomeWin'] == 1)) |
            ((df_past['AwayTeam'] == df_past['T1']) & (df_past['AwayWin'] == 1)),
            1, 0
        )
        df_past['Win_T2'] = np.where(
            ((df_past['HomeTeam'] == df_past['T2']) & (df_past['HomeWin'] == 1)) |
            ((df_past['AwayTeam'] == df_past['T2']) & (df_past['AwayWin'] == 1)),
            1, 0
        )

        # Sort for cumulative counting
        df_past = df_past.sort_values('Date')

        # Precompute cumulative wins per pair
        df_past['CumWins_T1'] = df_past.groupby(['T1', 'T2'])['Win_T1'].cumsum()
        df_past['CumWins_T2'] = df_past.groupby(['T1', 'T2'])['Win_T2'].cumsum()
        df_past['MatchesPlayed'] = df_past.groupby(['T1', 'T2']).cumcount() + 1

        # Function to get stats for a given fixture
        def get_stats(row):
            T1, T2, match_date = row['T1'], row['T2'], row['Date']
            # Filter past matches strictly before this fixture's date
            h2h_matches = df_past[(df_past['T1'] == T1) & (df_past['T2'] == T2) & (df_past['Date'] < match_date)]
            if h2h_matches.empty:
                return pd.Series([0, 0, 0])  # no matches yet
            last_match = h2h_matches.iloc[-1]  # most recent before fixture
            # Map wins back to home/away for the current row
            home_wins = last_match['CumWins_T1'] if row['HomeTeam'] == T1 else last_match['CumWins_T2']
            away_wins = last_match['CumWins_T1'] if row['AwayTeam'] == T1 else last_match['CumWins_T2']
            matches_played = len(h2h_matches)
            return pd.Series([home_wins, away_wins, matches_played])

        df_future[['CumHomeWins', 'CumAwayWins', 'H2H_Matches']] = df_future.apply(get_stats, axis=1)
        df_future['H2H_Score'] = df_future['CumHomeWins'] - df_future['CumAwayWins']

        # Drop helper cols
        df_future = df_future.drop(columns=['T1', 'T2'])
        return df_future

    future_games_df = compute_h2h_from_history(historical_df, future_games_df)

    future_games_df['Home_Advantage'] = 1

    historical_df['HStr'] = (
    historical_df.groupby('HomeTeam')['FTHG'].shift().rolling(5).mean()
    - historical_df.groupby('HomeTeam')['FTAG'].shift().rolling(5).mean()
    )
    historical_df['AStr'] = (
        historical_df.groupby('AwayTeam')['FTAG'].shift().rolling(5).mean()
        - historical_df.groupby('AwayTeam')['FTHG'].shift().rolling(5).mean()
    )

    # --- 2. Reshape into team/opponent format ---
    home_df = historical_df[['Date', 'HomeTeam', 'HStr']].rename(
        columns={'HomeTeam': 'Team', 'HStr': 'TeamStrength'}
    )
    away_df = historical_df[['Date', 'AwayTeam', 'AStr']].rename(
        columns={'AwayTeam': 'Team', 'AStr': 'TeamStrength'}
    )

    team_strength = pd.concat([home_df, away_df], ignore_index=True).sort_values(['Team', 'Date'])

    # --- 3. Merge into future fixtures using merge_asof ---
    def merge_last_strength(fixtures_df, stats_df, team_col, new_col):
        return pd.merge_asof(
            fixtures_df.sort_values('Date'),
            stats_df.rename(columns={'Team': team_col, 'TeamStrength': new_col}).sort_values('Date'),
            on='Date',
            by=team_col,
            direction='backward'
        )

    future_games_df = merge_last_strength(future_games_df, team_strength, 'HomeTeam', 'HStr')
    future_games_df = merge_last_strength(future_games_df, team_strength, 'AwayTeam', 'AStr')

    future_games_df[['HStr', 'AStr']] = future_games_df[['HStr', 'AStr']].fillna(0)

    # --- 4. Opponent strength calculation ---
    # Make opponent-strength mapping from historical data
    home_opponent = historical_df[['Date', 'HomeTeam', 'AStr']].rename(
        columns={'HomeTeam': 'Team', 'AStr': 'OpponentStrength'}
    )
    away_opponent = historical_df[['Date', 'AwayTeam', 'HStr']].rename(
        columns={'AwayTeam': 'Team', 'HStr': 'OpponentStrength'}
    )

    opponent_strength = pd.concat([home_opponent, away_opponent], ignore_index=True).sort_values(['Team', 'Date'])

    # Rolling last 5 opponent strengths
    opponent_strength['OpponentStrength_Last5'] = (
        opponent_strength.groupby('Team')['OpponentStrength'].shift().rolling(5).mean()
    )

    # Merge into future games
    future_games_df = merge_last_strength(
        future_games_df,
        opponent_strength[['Date', 'Team', 'OpponentStrength_Last5']].rename(columns={'OpponentStrength_Last5': 'HOStr5'}),
        'HomeTeam',
        'HOStr5'
    )

    future_games_df = merge_last_strength(
        future_games_df,
        opponent_strength[['Date', 'Team', 'OpponentStrength_Last5']].rename(columns={'OpponentStrength_Last5': 'AOStr5'}),
        'AwayTeam',
        'AOStr5'
    )

    future_games_df[['HOStr5', 'AOStr5']] = future_games_df[['HOStr5', 'AOStr5']].fillna(0)

    return future_games_df

if __name__ == "__main__":

    print("------------------Initial setup, Exploring + Cleaning------------------")
    df = read_csv()
    print("------------------Initial dataframe------------------")
    print(df.head(), "\n")
    df = ensure_df_correct(df)
    print("------------------Cleaned dataframe------------------")
    print(df.head(), "\n")

    print("------------------Predictions on past games using initial dataset------------------")
    print("------------------Naive Random Forest (purely from csv)------------------")
    random_forest_from_csv(df)
    print("------------------Naive Logistic Regression (Just from stats in csv)------------------")
    logistic_regression_from_csv(df)

    print("------------------Predictions on past games using improved dataset------------------")
    print("------------------Improved dataframe (better indicative stats)------------------")
    better_df = add_better_features(df)

    print("\n------------------Better Logistic Regression (From processed stats)------------------")
    logistic_regression_from_process(better_df)
    print("------------------Better Random Forest (from processed stats)------------------")
    random_forest_from_process(better_df)

    print("------------------Predicting future games------------------")

    future_games = pd.DataFrame({
        'Date': ['15/08/2025'],
        'Time': ['20:00'],
        'HomeTeam': ['Liverpool'],
        'AwayTeam': ['Bournemouth']
    })

    X_future = prepare_future_game_features(better_df, future_games)
    random_forest_future_games(better_df, X_future)

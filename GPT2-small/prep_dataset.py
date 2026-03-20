import pandas as pd

df = pd.read_csv("/EmotionsCollection/emotions.csv")
# print(df.head())
print(len(df))
print(df['label'].value_counts())

exit()

def random_split(df, train_frac=0.7, validation_frac=0.1):
    df = df.sample(frac=1, random_state=123).reset_index(drop=True)

    train_end = int(len(df) * train_frac)
    validation_end = train_end + int(len(df) * validation_frac)

    train_df = df[:train_end]
    validation_df = df[train_end:validation_end]
    test_df = df[validation_end:]

    return train_df, validation_df, test_df

train_df, validation_df, test_df = random_split(df, 0.7, 0.1)

train_df.to_csv("/EmotionsCollection/train.csv", index=None)
validation_df.to_csv("/EmotionsCollection/validation.csv", index=None)
test_df.to_csv("/EmotionsCollection/test.csv", index=None)

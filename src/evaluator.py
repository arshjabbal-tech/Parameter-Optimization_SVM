import pandas as pd

def save_results(results, path):
    df = pd.DataFrame(results, columns=[
        "Sample #",
        "Best Accuracy",
        "Kernel",
        "C",
        "Gamma"
    ])

    # round values
    df["Best Accuracy"] = df["Best Accuracy"].round(3)
    df["C"] = df["C"].round(3)
    df["Gamma"] = df["Gamma"].round(3)

    # sort (optional but looks good)
    df = df.sort_values(by="Best Accuracy", ascending=False)

    # save
    df.to_csv(path, index=False)

    # ALSO PRINT NICE TABLE 🔥
    print("\nFinal Results Table:\n")
    print(df.to_string(index=False))
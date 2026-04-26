import matplotlib.pyplot as plt
import pandas as pd

def plot_convergence(convergence, path):
    plt.figure()
    plt.plot(convergence)
    plt.xlabel("Iteration")
    plt.ylabel("Accuracy")
    plt.title("Convergence Graph (Best SVM)")
    plt.grid()

    plt.savefig(path)
    plt.close()


def save_table_image(csv_path, image_path):
    df = pd.read_csv(csv_path)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis('tight')
    ax.axis('off')

    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        loc='center',
        cellLoc='center'
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)

    # bold header
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight='bold')

    plt.savefig(image_path, bbox_inches='tight')
    plt.close()
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree

from sklearn.metrics import accuracy_score 
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

df = pd.read_csv(Path(__file__).resolve().parent / "breast_cancer_wisconsin_clean.csv")

print(df.head())
print(df.shape)
print(df.info())
print(df.isnull().sum())
print(df["diagnosis"].value_counts())


x = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

print(x.head())
print(x.shape)

print(y.head())
print(y.shape)

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=.2,
    random_state=42,
    stratify = y,
)


print(x_train.head())
print(x_test.shape)

print(y_train.head())
print(y_test.shape)

model_of_decision_tree = DecisionTreeClassifier(
    criterion="gini",
    random_state=42,
)

model_of_decision_tree.fit(x_train , y_train )


y_pred = model_of_decision_tree.predict(x_test)
accuracy = accuracy_score(y_test , y_pred)

print ("Accuracy:  " , accuracy)
print ("classification Report :  " , classification_report (y_test, y_pred))
print ("confusion Matrix  :  " , confusion_matrix (y_test, y_pred))


plt.figure(figsize=(30, 18))


plot_tree(
    model_of_decision_tree,
    feature_names=x.columns,
    class_names=["Benign", "Malignant"],
    filled=True ,
    rounded=True,
    fontsize=7,
    max_depth=4,
)


plt.title(
    "Decision Tree Visualization",
    fontsize=20,
    fontweight="bold",
    color="#334155",
    pad=25
)


plt.tight_layout(pad=0.5)
VIS = Path(__file__).resolve().parent / "visualization"
VIS.mkdir(exist_ok=True)
plt.savefig(VIS / "decision_tree_all_features.png", dpi=150, bbox_inches="tight")
plt.show()



import json
exp_file = VIS / "experiment_1_best.json"



if exp_file.exists():
    
    
    selected = json.load(open(exp_file))["selected_features"]
    sel_model = DecisionTreeClassifier(criterion="gini", random_state=42).fit(x_train[selected], y_train)
    sel_pred = sel_model.predict(x_test[selected])
    print("\n--- Decision Tree on the", len(selected), "GA-selected features ---")
    print("Accuracy:  ", accuracy_score(y_test, sel_pred))
    print(classification_report(y_test, sel_pred))
    print(confusion_matrix(y_test, sel_pred))
    
    
    plt.figure(figsize=(30, 18))
    
    
    plot_tree(sel_model, feature_names=selected, class_names=["Benign", "Malignant"], filled=True, rounded=True, fontsize=7, max_depth=4)
    plt.title(f"Decision Tree on GA-selected features ({len(selected)} of {x.shape[1]})",fontsize=20, fontweight="bold", color="#334155", pad=25)
    plt.tight_layout(pad=0.5)
    plt.savefig(VIS / "decision_tree_selected_features.png", dpi=150, bbox_inches="tight")
    plt.show()

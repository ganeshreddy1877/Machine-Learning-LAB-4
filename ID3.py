import pandas as pd
import numpy as np
import json

def calculate_entropy(target_col):
    """Measures the uncertainty or impurity within the target column."""
    elements, counts = np.unique(target_col, return_counts=True)
    entropy = np.sum([
        (-counts[i] / np.sum(counts)) * np.log2(counts[i] / np.sum(counts)) 
        for i in range(len(elements))
    ])
    return entropy

def calculate_information_gain(data, feature_name, target_name, verbose=False):
    """Measures reduction in entropy after splitting data by a feature."""
    total_entropy = calculate_entropy(data[target_name])
    vals, counts = np.unique(data[feature_name], return_counts=True)
    
    weighted_entropy = np.sum([
        (counts[i] / np.sum(counts)) * 
        calculate_entropy(data.where(data[feature_name] == vals[i]).dropna()[target_name]) 
        for i in range(len(vals))
    ])
    
    information_gain = total_entropy - weighted_entropy
    
    if verbose:
        print(f" - Feature [{feature_name:15}]: Information Gain = {information_gain:.4f}")
        
    return information_gain

def fit_tree(data, original_data, features, target_name):
    """Recursively builds the logical ID3 Decision Tree structure."""
    # 1. If all targets are identical, return that label
    if len(np.unique(data[target_name])) <= 1:
        return np.unique(data[target_name])[0]
    
    # 2. If the slice is empty, return the most common label in the parent data
    elif len(data) == 0:
        vals, counts = np.unique(original_data[target_name], return_counts=True)
        return vals[np.argmax(counts)]
    
    # 3. If no attributes remain, return the dominant label of the current slice
    elif len(features) == 0:
        vals, counts = np.unique(data[target_name], return_counts=True)
        return vals[np.argmax(counts)]
    
    # 4. Standard tree growth logic
    else:
        # Calculate gain for all remaining features in this split
        item_values = [calculate_information_gain(data, feature, target_name) for feature in features]
        best_feature_idx = np.argmax(item_values)
        best_feature = features[best_feature_idx]
        
        tree = {best_feature: {}}
        remaining_features = [f for f in features if f != best_feature]
        
        for value in np.unique(data[best_feature]):
            sub_data = data.where(data[best_feature] == value).dropna()
            subtree = fit_tree(sub_data, original_data, remaining_features, target_name)
            tree[best_feature][value] = subtree
            
        return tree

def process_lab4(file_name, target_column):
    """Loads CSV, prints information gain calculations, and runs ID3 logic."""
    try:
        df = pd.read_csv(file_name)
    except FileNotFoundError:
        print(f"Error: The file '{file_name}' was not found.")
        return

    # Clean header text spacing
    df.columns = df.columns.str.strip()
    
    # Drop the Row ID (RID) if it exists since it's not a real learning feature
    if 'RID' in df.columns:
        df = df.drop(columns=['RID'])

    if target_column not in df.columns:
        print(f"Error: Target column '{target_column}' missing. Found: {list(df.columns)}")
        return

    features = [col for col in df.columns if col != target_column]
    
    print("=" * 55)
    print("       STEP 1: ROOT NODE INFORMATION GAIN PROCESSES       ")
    print("=" * 55)
    base_entropy = calculate_entropy(df[target_column])
    print(f"Base Entropy of '{target_column}': {base_entropy:.4f}\n")
    
    # Run and log the explicit Information Gain calculation for each primary column
    for feature in features:
        calculate_information_gain(df, feature, target_column, verbose=True)
        
    print("\n" + "=" * 55)
    print("       STEP 2: GENERATING COMPLETE TREE RULES       ")
    print("=" * 55)
    
    # Run the recursive algorithm to fetch final mappings
    tree = fit_tree(df, df, features, target_column)
    print("Structure built successfully!\n")
    print(json.dumps(tree, indent=4, default=str))

# --- RUN BLOCK ---
if __name__ == "__main__":
    process_lab4(file_name="Lab4 CSV.csv", target_column="Class buys Computer")

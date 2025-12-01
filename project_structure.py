import os

# ---- Folder structure ----
folders = [
    "data",
    "src",
    "models",
    "app"
]

# ---- Files with initial content ----
files = {
    "src/preprocess.py": "",
    "src/eda.py": "",
    "src/features.py": "",
    "src/embeddings.py": "",
    "src/train_ml.py": "",
    "src/train_bert.py": "",
    "src/evaluate.py": "",
    "src/error_analysis.py": "",
    "app/streamlit_app.py": "",
    "requirements.txt": "",
}

def create_folders_and_files():
    print("\n📁 Creating folder structure...\n")

    # Create folders
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        print(f"✔️ Folder created: {folder}")

    print("\n📝 Creating files...\n")

    # Create files
    for filepath, content in files.items():
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"✔️ File created: {filepath}")

    print("\n🎉 Project structure created successfully!")

if __name__ == "__main__":
    create_folders_and_files()

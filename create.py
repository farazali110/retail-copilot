import os

# Get the project root (where this script is running)
project_root = os.path.dirname(os.path.abspath(__file__))

def list_files_folders(root):
    for entry in os.listdir(root):
        if entry == "venv":  # Skip venv folder
            continue
        entry_path = os.path.join(root, entry)
        if os.path.isdir(entry_path):
            print(f"Folder: {entry_path}")
            # Recursively list contents of the folder
            list_files_folders(entry_path)
        else:
            print(f"File: {entry_path}")

print(f"Project root: {project_root}\n")
list_files_folders(project_root)

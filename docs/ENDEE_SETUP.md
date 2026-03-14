# Endee Local Dependency Setup

This document explains how the Endee vector database is set up as a local dependency for the Endee AI Semantic Search System.

## Overview

The project uses a forked version of the Endee vector database as a local dependency. The setup process involves:
1. Starring the official Endee repository
2. Forking the repository to your GitHub account
3. Cloning the forked repository to the local `./dependencies/endee` directory

## Setup Process

### Prerequisites

- GitHub Personal Access Token with the following permissions:
  - `repo` (for forking repositories)
  - `public_repo` (for starring public repositories)
- Git installed and accessible in PATH
- Internet connection

### Running the Setup

Use the `setup` command to automatically fork and clone the Endee repository:

```bash
python main.py setup --github-token YOUR_GITHUB_TOKEN
```

This command will:
1. ⭐ Star the official Endee repository at https://github.com/endee-io/endee
2. 🔱 Fork the repository to your GitHub account
3. 📥 Clone the forked repository to `./dependencies/endee`

### Example Output

```
Setting up Endee repository...
⭐ Attempting to star repository: https://github.com/endee-io/endee
✓ Repository starred successfully
🔱 Forking repository to your account...
✓ Repository forked successfully: https://github.com/YOUR_USERNAME/endee
📥 Cloning forked repository to: ./dependencies/endee
✓ Repository cloned successfully to: ./dependencies/endee

✅ Setup completed successfully!

Endee repository has been:
  - Starred at: https://github.com/endee-io/endee
  - Forked to: https://github.com/YOUR_USERNAME/endee
  - Cloned to: ./dependencies/endee

You can now use Endee as a local dependency in your project.
```

## Directory Structure

After setup, the Endee repository will be located at:

```
./dependencies/endee/
├── .git/
├── docs/
├── infra/
├── src/
├── tests/
├── third_party/
├── CMakeLists.txt
├── docker-compose.yml
├── install.sh
├── run.sh
├── README.md
└── LICENSE
```

## Using Endee

### Installation

Endee is a C++ application that needs to be built and installed. Follow the instructions in the Endee repository:

```bash
cd ./dependencies/endee
chmod +x ./install.sh ./run.sh
./install.sh
```

For detailed installation instructions, see `./dependencies/endee/docs/getting-started.md`.

### Integration

The Endee AI Semantic Search System will integrate with Endee through:
- Python client libraries (to be implemented in Task 6.2)
- REST API endpoints
- Direct database connections

## Troubleshooting

### Token Permission Issues

If you encounter a 403 error about "Resource not accessible by personal access token":
- Ensure your GitHub token has `repo` and `public_repo` scopes
- Create a new token at: https://github.com/settings/tokens
- Select the required permissions when creating the token

### Git Not Found

If you see "Git is not installed or not found in PATH":
- Install Git from https://git-scm.com/downloads
- Ensure Git is added to your system PATH
- Restart your terminal/command prompt after installation

### Directory Already Exists

If the `./dependencies/endee` directory already exists and is not empty:
- The setup will skip cloning to avoid overwriting existing data
- Remove the directory if you want to re-clone: `rm -rf ./dependencies/endee`

### Network Issues

If cloning times out or fails:
- Check your internet connection
- The clone operation has a 5-minute timeout
- Large repositories may take longer on slow connections

## Next Steps

After setting up Endee:
1. Build and install Endee following its documentation
2. Implement the Endee integration wrapper (Task 6.2)
3. Configure the Document Store to use Endee as the vector database backend

## References

- Official Endee Repository: https://github.com/endee-io/endee
- Endee Documentation: https://docs.endee.io/
- Endee Getting Started: ./dependencies/endee/docs/getting-started.md

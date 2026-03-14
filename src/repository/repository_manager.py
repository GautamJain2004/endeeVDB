"""Repository Manager for GitHub operations.

This module handles GitHub repository operations including starring, forking,
and cloning repositories.
"""

import logging
import subprocess
from pathlib import Path

from github import Auth, Github, GithubException, RateLimitExceededException

logger = logging.getLogger(__name__)


class RepositoryManager:
    """Manages GitHub repository operations.

    This class provides methods to interact with GitHub repositories including
    starring, forking, and cloning operations. It handles authentication,
    error handling, and rate limiting.
    """

    def __init__(self, github_token: str):
        """Initialize with GitHub authentication token.

        Args:
            github_token: GitHub personal access token for API authentication

        Raises:
            ValueError: If github_token is empty or invalid
        """
        if not github_token or not github_token.strip():
            raise ValueError("GitHub token cannot be empty")

        auth = Auth.Token(github_token)
        self._github = Github(auth=auth)
        self._token = github_token
        logger.info("RepositoryManager initialized successfully")

    def star_repository(self, repo_url: str) -> bool:
        """Star the specified GitHub repository.

        Args:
            repo_url: Full GitHub repository URL (e.g., https://github.com/owner/repo)

        Returns:
            True if repository was starred successfully, False otherwise

        Raises:
            ValueError: If repo_url is invalid or empty
            GithubException: If API operation fails
        """
        if not repo_url or not repo_url.strip():
            raise ValueError("Repository URL cannot be empty")

        try:
            repo_path = self._extract_repo_path(repo_url)
            repo = self._github.get_repo(repo_path)

            # Get authenticated user
            user = self._github.get_user()

            # Check if already starred
            if hasattr(user, "has_in_starred") and user.has_in_starred(repo):
                logger.info(f"Repository {repo_path} is already starred")
                return True

            # Star the repository
            if hasattr(user, "add_to_starred"):
                user.add_to_starred(repo)
                logger.info(f"Successfully starred repository: {repo_path}")
                return True
            else:
                raise GithubException(
                    status=403,
                    data={
                        "message": "User does not have permission to star repositories"
                    },
                )
            return True

        except RateLimitExceededException as e:
            logger.error(f"GitHub API rate limit exceeded: {e}")
            raise GithubException(
                status=403,
                data={"message": "API rate limit exceeded. Please try again later."},
            )
        except GithubException as e:
            logger.error(f"Failed to star repository {repo_url}: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error starring repository {repo_url}: {e}")
            raise GithubException(
                status=500, data={"message": f"Unexpected error: {str(e)}"}
            )

    def fork_repository(self, repo_url: str) -> str:
        """Fork the specified repository to the authenticated user's account.

        Args:
            repo_url: Full GitHub repository URL (e.g., https://github.com/owner/repo)

        Returns:
            URL of the forked repository

        Raises:
            ValueError: If repo_url is invalid or empty
            GithubException: If API operation fails
        """
        if not repo_url or not repo_url.strip():
            raise ValueError("Repository URL cannot be empty")

        try:
            repo_path = self._extract_repo_path(repo_url)
            repo = self._github.get_repo(repo_path)

            # Check if fork already exists
            user = self._github.get_user()
            try:
                existing_fork = user.get_repo(repo.name)
                if (
                    existing_fork.fork
                    and existing_fork.parent.full_name == repo.full_name
                ):
                    logger.info(
                        f"Fork of {repo_path} already exists: {existing_fork.html_url}"
                    )
                    return existing_fork.html_url
            except GithubException:
                # Fork doesn't exist, proceed with forking
                pass

            # Create fork
            logger.info(f"Forking repository: {repo_path}")
            if hasattr(user, "create_fork"):
                forked_repo = user.create_fork(repo)
                logger.info(
                    f"Successfully forked repository to: {forked_repo.html_url}"
                )
                return forked_repo.html_url
            else:
                raise GithubException(
                    status=403,
                    data={
                        "message": "User does not have permission to fork repositories"
                    },
                )

        except RateLimitExceededException as e:
            logger.error(f"GitHub API rate limit exceeded: {e}")
            raise GithubException(
                status=403,
                data={"message": "API rate limit exceeded. Please try again later."},
            )
        except GithubException as e:
            logger.error(f"Failed to fork repository {repo_url}: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error forking repository {repo_url}: {e}")
            raise GithubException(
                status=500, data={"message": f"Unexpected error: {str(e)}"}
            )

    def clone_repository(self, repo_url: str, target_path: str) -> bool:
        """Clone repository to local path using git command-line tools.

        Args:
            repo_url: Full GitHub repository URL (e.g., https://github.com/owner/repo)
            target_path: Local directory path where repository should be cloned

        Returns:
            True if repository was cloned successfully, False otherwise

        Raises:
            ValueError: If repo_url or target_path is invalid or empty
            RuntimeError: If git command fails
        """
        if not repo_url or not repo_url.strip():
            raise ValueError("Repository URL cannot be empty")
        if not target_path or not target_path.strip():
            raise ValueError("Target path cannot be empty")

        target = Path(target_path)

        # Check if target directory already exists and is not empty
        if target.exists():
            if target.is_file():
                raise ValueError(f"Target path exists and is a file: {target_path}")
            if any(target.iterdir()):
                logger.warning(
                    f"Target directory already exists and is not empty: {target_path}"
                )
                return False

        try:

            # Create parent directories if they don't exist
            target.parent.mkdir(parents=True, exist_ok=True)

            # Execute git clone command
            logger.info(f"Cloning repository {repo_url} to {target_path}")
            result = subprocess.run(
                ["git", "clone", repo_url, str(target)],
                capture_output=True,
                text=True,
                timeout=300,  # 5 minute timeout
            )

            if result.returncode != 0:
                error_msg = result.stderr.strip() if result.stderr else "Unknown error"
                logger.error(f"Git clone failed: {error_msg}")
                raise RuntimeError(f"Failed to clone repository: {error_msg}")

            logger.info(f"Successfully cloned repository to: {target_path}")
            return True

        except subprocess.TimeoutExpired:
            logger.error(f"Git clone operation timed out after 300 seconds")
            raise RuntimeError(
                "Clone operation timed out. Repository may be too large or network is slow."
            )
        except FileNotFoundError:
            logger.error(
                "Git command not found. Please ensure git is installed and in PATH"
            )
            raise RuntimeError("Git is not installed or not found in PATH")
        except Exception as e:
            logger.error(f"Unexpected error cloning repository {repo_url}: {e}")
            raise RuntimeError(f"Failed to clone repository: {str(e)}")

    def _extract_repo_path(self, repo_url: str) -> str:
        """Extract owner/repo path from GitHub URL.

        Handles various GitHub URL formats including HTTPS and SSH URLs,
        with or without .git extension. Extracts the owner/repo portion
        needed for GitHub API calls.

        Args:
            repo_url: Full GitHub repository URL

        Returns:
            Repository path in format "owner/repo"

        Raises:
            ValueError: If URL format is invalid

        Examples:
            >>> _extract_repo_path("https://github.com/owner/repo")
            "owner/repo"
            >>> _extract_repo_path("https://github.com/owner/repo.git")
            "owner/repo"
        """
        # Remove trailing slashes and .git extension for normalization
        url = repo_url.rstrip("/").rstrip(".git")

        # Handle different URL formats (HTTPS, SSH, etc.)
        if "github.com/" in url:
            # Extract path after github.com/
            parts = url.split("github.com/")
            if len(parts) != 2:
                raise ValueError(f"Invalid GitHub URL format: {repo_url}")

            repo_path = parts[1]

            # Validate format (should be owner/repo, possibly with additional path)
            path_parts = repo_path.split("/")
            if len(path_parts) < 2:
                raise ValueError(f"Invalid repository path format: {repo_path}")

            # Return owner/repo (ignore any additional path components like /tree/branch)
            return f"{path_parts[0]}/{path_parts[1]}"
        else:
            raise ValueError(f"URL does not contain github.com: {repo_url}")

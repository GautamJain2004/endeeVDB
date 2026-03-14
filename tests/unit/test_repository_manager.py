"""Unit tests for RepositoryManager class."""

import pytest
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
import subprocess

from github import GithubException, RateLimitExceededException
from src.repository import RepositoryManager


class TestRepositoryManagerInit:
    """Tests for RepositoryManager initialization."""

    def test_init_with_valid_token(self):
        """Test initialization with valid token."""
        token = "ghp_validtoken123"
        manager = RepositoryManager(token)
        assert manager is not None

    def test_init_with_empty_token_raises_error(self):
        """Test initialization with empty token raises ValueError."""
        with pytest.raises(ValueError, match="GitHub token cannot be empty"):
            RepositoryManager("")

    def test_init_with_whitespace_token_raises_error(self):
        """Test initialization with whitespace-only token raises ValueError."""
        with pytest.raises(ValueError, match="GitHub token cannot be empty"):
            RepositoryManager("   ")


class TestStarRepository:
    """Tests for star_repository method."""

    @patch("src.repository.repository_manager.Github")
    def test_star_repository_success(self, mock_github_class):
        """Test successfully starring a repository."""
        # Setup mocks
        mock_github = Mock()
        mock_github_class.return_value = mock_github

        mock_user = Mock()
        mock_repo = Mock()
        mock_user.has_in_starred.return_value = False
        mock_github.get_user.return_value = mock_user
        mock_github.get_repo.return_value = mock_repo

        # Test
        manager = RepositoryManager("test_token")
        result = manager.star_repository("https://github.com/endee-io/endee")

        # Verify
        assert result is True
        mock_github.get_repo.assert_called_once_with("endee-io/endee")
        mock_user.add_to_starred.assert_called_once_with(mock_repo)

    @patch("src.repository.repository_manager.Github")
    def test_star_already_starred_repository(self, mock_github_class):
        """Test starring a repository that is already starred."""
        # Setup mocks
        mock_github = Mock()
        mock_github_class.return_value = mock_github

        mock_user = Mock()
        mock_repo = Mock()
        mock_user.has_in_starred.return_value = True
        mock_github.get_user.return_value = mock_user
        mock_github.get_repo.return_value = mock_repo

        # Test
        manager = RepositoryManager("test_token")
        result = manager.star_repository("https://github.com/endee-io/endee")

        # Verify
        assert result is True
        mock_user.add_to_starred.assert_not_called()

    def test_star_repository_with_empty_url_raises_error(self):
        """Test starring with empty URL raises ValueError."""
        manager = RepositoryManager("test_token")
        with pytest.raises(ValueError, match="Repository URL cannot be empty"):
            manager.star_repository("")

    @patch("src.repository.repository_manager.Github")
    def test_star_repository_rate_limit_exceeded(self, mock_github_class):
        """Test handling of rate limit exceeded error."""
        # Setup mocks
        mock_github = Mock()
        mock_github_class.return_value = mock_github

        mock_user = Mock()
        mock_user.has_in_starred.side_effect = RateLimitExceededException(
            status=403, data={"message": "API rate limit exceeded"}
        )
        mock_github.get_user.return_value = mock_user
        mock_github.get_repo.return_value = Mock()

        # Test
        manager = RepositoryManager("test_token")
        with pytest.raises(GithubException, match="API rate limit exceeded"):
            manager.star_repository("https://github.com/endee-io/endee")


class TestForkRepository:
    """Tests for fork_repository method."""

    @patch("src.repository.repository_manager.Github")
    def test_fork_repository_success(self, mock_github_class):
        """Test successfully forking a repository."""
        # Setup mocks
        mock_github = Mock()
        mock_github_class.return_value = mock_github

        mock_user = Mock()
        mock_repo = Mock()
        mock_repo.name = "endee"
        mock_repo.full_name = "endee-io/endee"

        mock_forked_repo = Mock()
        mock_forked_repo.html_url = "https://github.com/testuser/endee"

        mock_user.get_repo.side_effect = GithubException(status=404, data={})
        mock_user.create_fork.return_value = mock_forked_repo

        mock_github.get_user.return_value = mock_user
        mock_github.get_repo.return_value = mock_repo

        # Test
        manager = RepositoryManager("test_token")
        result = manager.fork_repository("https://github.com/endee-io/endee")

        # Verify
        assert result == "https://github.com/testuser/endee"
        mock_user.create_fork.assert_called_once_with(mock_repo)

    @patch("src.repository.repository_manager.Github")
    def test_fork_already_forked_repository(self, mock_github_class):
        """Test forking a repository that is already forked."""
        # Setup mocks
        mock_github = Mock()
        mock_github_class.return_value = mock_github

        mock_user = Mock()
        mock_repo = Mock()
        mock_repo.name = "endee"
        mock_repo.full_name = "endee-io/endee"

        mock_existing_fork = Mock()
        mock_existing_fork.fork = True
        mock_existing_fork.parent = Mock()
        mock_existing_fork.parent.full_name = "endee-io/endee"
        mock_existing_fork.html_url = "https://github.com/testuser/endee"

        mock_user.get_repo.return_value = mock_existing_fork
        mock_github.get_user.return_value = mock_user
        mock_github.get_repo.return_value = mock_repo

        # Test
        manager = RepositoryManager("test_token")
        result = manager.fork_repository("https://github.com/endee-io/endee")

        # Verify
        assert result == "https://github.com/testuser/endee"
        mock_user.create_fork.assert_not_called()

    def test_fork_repository_with_empty_url_raises_error(self):
        """Test forking with empty URL raises ValueError."""
        manager = RepositoryManager("test_token")
        with pytest.raises(ValueError, match="Repository URL cannot be empty"):
            manager.fork_repository("")

    @patch("src.repository.repository_manager.Github")
    def test_fork_repository_rate_limit_exceeded(self, mock_github_class):
        """Test handling of rate limit exceeded error during fork."""
        # Setup mocks
        mock_github = Mock()
        mock_github_class.return_value = mock_github

        mock_user = Mock()
        mock_repo = Mock()
        mock_repo.name = "endee"

        mock_user.get_repo.side_effect = GithubException(status=404, data={})
        mock_user.create_fork.side_effect = RateLimitExceededException(
            status=403, data={"message": "API rate limit exceeded"}
        )

        mock_github.get_user.return_value = mock_user
        mock_github.get_repo.return_value = mock_repo

        # Test
        manager = RepositoryManager("test_token")
        with pytest.raises(GithubException, match="API rate limit exceeded"):
            manager.fork_repository("https://github.com/endee-io/endee")


class TestCloneRepository:
    """Tests for clone_repository method."""

    @patch("subprocess.run")
    def test_clone_repository_success(self, mock_run):
        """Test successfully cloning a repository."""
        # Setup mock
        mock_run.return_value = Mock(returncode=0, stderr="", stdout="")

        # Test
        manager = RepositoryManager("test_token")
        result = manager.clone_repository(
            "https://github.com/endee-io/endee", "./test_clone"
        )

        # Verify
        assert result is True
        mock_run.assert_called_once()
        call_args = mock_run.call_args
        # Path normalization may differ, so check the command components
        assert call_args[0][0][0] == "git"
        assert call_args[0][0][1] == "clone"
        assert call_args[0][0][2] == "https://github.com/endee-io/endee"

    def test_clone_repository_with_empty_url_raises_error(self):
        """Test cloning with empty URL raises ValueError."""
        manager = RepositoryManager("test_token")
        with pytest.raises(ValueError, match="Repository URL cannot be empty"):
            manager.clone_repository("", "./test_clone")

    def test_clone_repository_with_empty_path_raises_error(self):
        """Test cloning with empty path raises ValueError."""
        manager = RepositoryManager("test_token")
        with pytest.raises(ValueError, match="Target path cannot be empty"):
            manager.clone_repository("https://github.com/endee-io/endee", "")

    @patch("subprocess.run")
    def test_clone_repository_git_command_fails(self, mock_run):
        """Test handling of git command failure."""
        # Setup mock
        mock_run.return_value = Mock(
            returncode=1, stderr="fatal: repository not found", stdout=""
        )

        # Test
        manager = RepositoryManager("test_token")
        with pytest.raises(RuntimeError, match="Failed to clone repository"):
            manager.clone_repository("https://github.com/invalid/repo", "./test_clone")

    @patch("subprocess.run")
    def test_clone_repository_timeout(self, mock_run):
        """Test handling of clone timeout."""
        # Setup mock
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="git clone", timeout=300)

        # Test
        manager = RepositoryManager("test_token")
        with pytest.raises(RuntimeError, match="Clone operation timed out"):
            manager.clone_repository(
                "https://github.com/endee-io/endee", "./test_clone"
            )

    @patch("subprocess.run")
    def test_clone_repository_git_not_found(self, mock_run):
        """Test handling when git is not installed."""
        # Setup mock
        mock_run.side_effect = FileNotFoundError()

        # Test
        manager = RepositoryManager("test_token")
        with pytest.raises(RuntimeError, match="Git is not installed"):
            manager.clone_repository(
                "https://github.com/endee-io/endee", "./test_clone"
            )

    @patch("subprocess.run")
    @patch("pathlib.Path.exists")
    @patch("pathlib.Path.is_file")
    def test_clone_repository_target_is_file(self, mock_is_file, mock_exists, mock_run):
        """Test cloning when target path is an existing file."""
        # Setup mocks
        mock_exists.return_value = True
        mock_is_file.return_value = True

        # Test
        manager = RepositoryManager("test_token")
        with pytest.raises(ValueError, match="Target path exists and is a file"):
            manager.clone_repository(
                "https://github.com/endee-io/endee", "./existing_file.txt"
            )

    @patch("subprocess.run")
    @patch("pathlib.Path.exists")
    @patch("pathlib.Path.is_file")
    @patch("pathlib.Path.iterdir")
    def test_clone_repository_target_not_empty(
        self, mock_iterdir, mock_is_file, mock_exists, mock_run
    ):
        """Test cloning when target directory is not empty."""
        # Setup mocks
        mock_exists.return_value = True
        mock_is_file.return_value = False
        mock_iterdir.return_value = [Path("some_file.txt")]

        # Test
        manager = RepositoryManager("test_token")
        result = manager.clone_repository(
            "https://github.com/endee-io/endee", "./existing_dir"
        )

        # Verify - should return False for non-empty directory
        assert result is False
        mock_run.assert_not_called()


class TestExtractRepoPath:
    """Tests for _extract_repo_path helper method."""

    def test_extract_repo_path_https_url(self):
        """Test extracting repo path from HTTPS URL."""
        manager = RepositoryManager("test_token")
        result = manager._extract_repo_path("https://github.com/endee-io/endee")
        assert result == "endee-io/endee"

    def test_extract_repo_path_with_trailing_slash(self):
        """Test extracting repo path from URL with trailing slash."""
        manager = RepositoryManager("test_token")
        result = manager._extract_repo_path("https://github.com/endee-io/endee/")
        assert result == "endee-io/endee"

    def test_extract_repo_path_with_git_extension(self):
        """Test extracting repo path from URL with .git extension."""
        manager = RepositoryManager("test_token")
        result = manager._extract_repo_path("https://github.com/endee-io/endee.git")
        assert result == "endee-io/endee"

    def test_extract_repo_path_with_additional_path(self):
        """Test extracting repo path from URL with additional path components."""
        manager = RepositoryManager("test_token")
        result = manager._extract_repo_path(
            "https://github.com/endee-io/endee/tree/main"
        )
        assert result == "endee-io/endee"

    def test_extract_repo_path_invalid_url_no_github(self):
        """Test extracting repo path from non-GitHub URL raises error."""
        manager = RepositoryManager("test_token")
        with pytest.raises(ValueError, match="URL does not contain github.com"):
            manager._extract_repo_path("https://gitlab.com/owner/repo")

    def test_extract_repo_path_invalid_format(self):
        """Test extracting repo path from invalid format raises error."""
        manager = RepositoryManager("test_token")
        with pytest.raises(ValueError, match="Invalid repository path format"):
            manager._extract_repo_path("https://github.com/onlyowner")

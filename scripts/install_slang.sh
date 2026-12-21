#!/usr/bin/env bash
set -euo pipefail

SLANG_VERSION="2026.24.2"
SLANG_ARCHIVE="slang-${SLANG_VERSION}-linux-x86_64-glibc-2.28.tar.gz"
SLANG_URL="https://github.com/shader-slang/slang/releases/download/v${SLANG_VERSION}/${SLANG_ARCHIVE}"
SLANG_SHA256="043e3a4e6ad9a22354e4eb7f4ee4738557f65c49bf6174d22b5369d45707c633"

INSTALL_DIR="${1:-${SLANG_INSTALL_DIR:-${HOME}/.local/share/tethys/slang/${SLANG_VERSION}}}"
INSTALL_DIR="${INSTALL_DIR%/}"

# Idempotent fast-path: skip download if a working pinned slangc is already installed.
if [[ -x "${INSTALL_DIR}/bin/slangc" ]] && "${INSTALL_DIR}/bin/slangc" -v 2>&1 | grep -Fq "${SLANG_VERSION}"; then
  printf '%s\n' "${INSTALL_DIR}"
  exit 0
fi

PARENT_DIR="$(dirname "${INSTALL_DIR}")"
mkdir -p "${PARENT_DIR}"

TMP_DIR="$(mktemp -d)"
STAGE_DIR="$(mktemp -d "${PARENT_DIR}/.slang-stage.XXXXXX")"
BACKUP_DIR=""

cleanup() {
  rm -rf "${TMP_DIR}"
  if [[ -n "${STAGE_DIR}" && -d "${STAGE_DIR}" ]]; then
    rm -rf "${STAGE_DIR}"
  fi
  if [[ -n "${BACKUP_DIR}" && -d "${BACKUP_DIR}" ]]; then
    rm -rf "${BACKUP_DIR}"
  fi
}
trap cleanup EXIT

ARCHIVE_PATH="${TMP_DIR}/${SLANG_ARCHIVE}"

curl -fsSL --retry 3 --retry-delay 2 -o "${ARCHIVE_PATH}" "${SLANG_URL}"

printf '%s  %s\n' "${SLANG_SHA256}" "${ARCHIVE_PATH}" | sha256sum -c - >&2

tar -xzf "${ARCHIVE_PATH}" -C "${STAGE_DIR}"

if [[ -x "${STAGE_DIR}/bin/slangc" ]]; then
  EXTRACT_ROOT="${STAGE_DIR}"
else
  FOUND_BIN="$(find "${STAGE_DIR}" -maxdepth 3 -type f -path '*/bin/slangc' | head -n 1 || true)"
  if [[ -z "${FOUND_BIN}" ]]; then
    echo "error: extracted archive did not contain bin/slangc" >&2
    exit 1
  fi
  EXTRACT_ROOT="$(dirname "$(dirname "${FOUND_BIN}")")"
fi

"${EXTRACT_ROOT}/bin/slangc" -v >/dev/null

if [[ -e "${INSTALL_DIR}" ]]; then
  BACKUP_DIR="$(mktemp -d "${PARENT_DIR}/.slang-backup.XXXXXX")"
  rm -rf "${BACKUP_DIR}"
  mv "${INSTALL_DIR}" "${BACKUP_DIR}"
fi

if [[ "${EXTRACT_ROOT}" == "${STAGE_DIR}" ]]; then
  mv "${STAGE_DIR}" "${INSTALL_DIR}"
  STAGE_DIR=""
else
  mv "${EXTRACT_ROOT}" "${INSTALL_DIR}"
fi

if [[ -n "${BACKUP_DIR}" && -d "${BACKUP_DIR}" ]]; then
  rm -rf "${BACKUP_DIR}"
  BACKUP_DIR=""
fi

"${INSTALL_DIR}/bin/slangc" -v >&2
printf '%s\n' "${INSTALL_DIR}"

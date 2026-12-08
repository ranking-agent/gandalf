{{/* vim: set filetype=mustache: */}}
{{/*
Expand the name of the chart.
*/}}
{{- define "gandalf.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{/*
Create a default fully qualified app name.
We truncate at 63 chars because some Kubernetes name fields are limited to this (by the DNS naming spec).
If release name contains chart name it will be used as a full name.
*/}}
{{- define "gandalf.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- $name := default .Chart.Name .Values.nameOverride -}}
{{- if contains $name .Release.Name -}}
{{- .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{/*
Create chart name and version as used by the chart label.
*/}}
{{- define "gandalf.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{/*
Common labels
*/}}
{{- define "gandalf.labels" -}}
helm.sh/chart: {{ include "gandalf.chart" . }}
{{ include "gandalf.selectorLabels" . }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end -}}

{{/*
Selector labels
*/}}
{{- define "gandalf.selectorLabels" -}}
app.kubernetes.io/name: {{ include "gandalf.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{/*
Shared hash of the gandalf loader source URLs. Drives loader Job re-runs and
gandalf worker rolls when `app.gandalf.loader.sources` changes.
*/}}
{{- define "gandalf.sourcesHash" -}}
{{- join "," .Values.app.gandalf.loader.sources | sha256sum | trunc 12 -}}
{{- end -}}

{{/*
Where the graph is on the shared volume.
*/}}
{{- define "gandalf.graphPath" -}}
{{- printf "%s/%s" .Values.app.gandalf.sharedData.mountPath .Values.app.gandalf.sharedData.graphDir -}}
{{- end -}}

{{/*
host:port of the Redis queue's Service.
*/}}
{{- define "gandalf.queueAddress" -}}
{{- printf "%s-queue:%d" (include "gandalf.fullname" .) (.Values.gandalf_queue.service.port | int) -}}
{{- end -}}

{{/*
Where a node keeps its own copy of the graph (app.gandalf.nodeLocal): one
directory per release, so two releases on a node do not share it.
*/}}
{{- define "gandalf.nodePath" -}}
{{- printf "%s/%s" (.Values.app.gandalf.nodeLocal.hostPath | trimSuffix "/") (include "gandalf.fullname" .) -}}
{{- end -}}

{{/*
The volume the API and worker pods read the graph from: the shared claim the
loader Job fills, or with app.gandalf.nodeLocal the directory on the pod's own
node that the graph DaemonSet fills.
*/}}
{{- define "gandalf.dataVolume" -}}
- name: {{ include "gandalf.fullname" . }}-data
  {{- if .Values.app.gandalf.nodeLocal.enabled }}
  hostPath:
    path: {{ include "gandalf.nodePath" . }}
    # Created empty if the DaemonSet has not reached this node yet; the
    # pod's init container then waits for the graph.
    type: DirectoryOrCreate
  {{- else }}
  persistentVolumeClaim:
    claimName: {{ include "gandalf.fullname" . }}-data
    readOnly: true
  {{- end }}
{{- end -}}

{{/*
The script that downloads app.gandalf.loader.sources into
app.gandalf.sharedData.mountPath and marks the data ready.  Run by the loader
Job against the shared volume, or with app.gandalf.nodeLocal by the graph
DaemonSet on every node against that node's own disk.
*/}}
{{- define "gandalf.loaderScript" -}}
set -euo pipefail
trap 'echo "FAILED at line $LINENO (exit code $?)" >&2' ERR

# DEST is derived from the SAME value as the volumeMount below,
# so the data files and the sentinel can never diverge onto
# different filesystems.
DEST="{{ .Values.app.gandalf.sharedData.mountPath }}"
GRAPH_PATH="{{ include "gandalf.graphPath" . }}"
SENTINEL="${DEST}/.data-ready"
CHECKSUM_FILE="${DEST}/.source-url-hash"
CURRENT_HASH="$SOURCES_HASH"

# Skip download if data exists and sources are unchanged.
{{- if .Values.app.gandalf.loader.skipIfExists }}
if [ -f "$SENTINEL" ] && [ -f "$CHECKSUM_FILE" ]; then
  EXISTING_HASH=$(cat "$CHECKSUM_FILE")
  if [ "$CURRENT_HASH" = "$EXISTING_HASH" ]; then
    echo "Data already present and sources unchanged - skipping download."
    exit 0
  else
    echo "Source URLs changed - re-downloading."
    # Tier 1 invariant: remove the readiness signal FIRST, so any
    # worker waiting on (hash match + .data-ready) blocks for the
    # whole refresh and can never read data mid-delete. Then drop
    # the stale hash, then wipe the data. Note: * does not match
    # dotfiles in sh; the ${DEST:?} guard prevents rm -rf /*.
    rm -f "$SENTINEL" "$CHECKSUM_FILE"
    rm -rf "${DEST:?}"/* "${DEST:?}"/.[!.]* || true
  fi
else
  # Sentinel and/or checksum missing -> volume is in an unknown or
  # partially-loaded state. Clear readiness first, then wipe.
  echo "Sentinel or checksum file missing - clearing volume and re-downloading."
  rm -f "$SENTINEL" "$CHECKSUM_FILE"
  rm -rf "${DEST:?}"/* "${DEST:?}"/.[!.]* || true
fi
{{- end }}

echo "Downloading data files..."
{{- range .Values.app.gandalf.loader.sources }}

echo "Fetching: {{ . }}"
FILENAME=$(basename "{{ . }}" | sed 's/?.*//')

{{- if or (hasSuffix ".tar.gz" .) (hasSuffix ".tgz" .) }}
wget -O "${DEST}/${FILENAME}" "{{ . }}"
tar xzvf "${DEST}/${FILENAME}" -C "$DEST"
rm -f "${DEST}/${FILENAME}"
{{- else if hasSuffix ".tar" . }}
wget -O - "{{ . }}" | tar xf - -C "$DEST"
{{- else if hasSuffix ".zip" . }}
wget -O "/tmp/${FILENAME}" "{{ . }}"
unzip -o "/tmp/${FILENAME}" -d "$DEST"
rm -f "/tmp/${FILENAME}"
{{- else }}
wget -O "${DEST}/${FILENAME}" "{{ . }}"
{{- end }}
{{- end }}

{{- if .Values.app.gandalf.loader.postDownloadCommand }}
echo "Running post-download command..."
{{ .Values.app.gandalf.loader.postDownloadCommand }}
{{- end }}

# Mark complete. Reached ONLY if everything above succeeded
# (set -e). Tier 1 write order: hash FIRST, readiness sentinel
# LAST, so the sentinel never exists alongside a not-yet-written
# or mismatched hash. The worker gates on (hash == expected AND
# sentinel present), so it cannot pass until both are in place.
#
# The sentinel's CONTENT is irrelevant (the worker only checks that
# it exists), so we avoid writing a date here -- a strftime format
# contains % characters that Helm templating mangled into
# %!(MISSING) markers. Writing the hash sidesteps that entirely.
echo "$CURRENT_HASH" > "$CHECKSUM_FILE"
echo "$CURRENT_HASH" > "$SENTINEL"
echo "Data download complete. Sentinel written to $SENTINEL"
{{- end -}}

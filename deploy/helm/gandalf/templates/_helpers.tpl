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
A container's `env`, holding the Slack webhook URL read from a Secret made
outside the chart (`app.gandalf.slackWebhook`). With no Secret named it
renders nothing and Slack is off. With one named the reference is required,
so a wrong name or key stops the pod from starting instead of turning Slack
off without a word. For the same reason a values file that still sets the
URL as a plain value, as it used to be, is refused.
*/}}
{{- define "gandalf.slackWebhookEnv" -}}
{{- if .Values.app.gandalf.slack_webhook_url -}}
{{- fail "app.gandalf.slack_webhook_url is no longer read: put the URL in a Secret and name it in app.gandalf.slackWebhook (existingSecret, key)" -}}
{{- end -}}
{{- with .Values.app.gandalf.slackWebhook -}}
{{- if .existingSecret -}}
env:
  - name: GANDALF_SLACK_WEBHOOK_URL
    valueFrom:
      secretKeyRef:
        name: {{ .existingSecret | quote }}
        key: {{ required "app.gandalf.slackWebhook.key is required when existingSecret is set" .key | quote }}
{{- end -}}
{{- end -}}
{{- end -}}
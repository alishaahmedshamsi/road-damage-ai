#!/usr/bin/env bash
# One-time Azure setup for the live app. Paste into Azure Cloud Shell (Bash).
# Creates: resource group, Container Apps environment,
# the container app (image from public ghcr.io), and a GitHub login identity (OIDC, no passwords).
set -e
RG=road-damage-rg
LOC=${LOC:-centralindia}  # Azure for Students allows: centralindia, koreacentral, uaenorth, polandcentral, austriaeast
APP=road-damage-ai
ENVNAME=road-damage-env
REPO=alishaahmedshamsi/road-damage-ai

for p in Microsoft.App Microsoft.OperationalInsights Microsoft.ManagedIdentity; do
  az provider register -n $p --wait
done
az extension add -n containerapp --upgrade -y >/dev/null 2>&1 || true

az group create -n $RG -l $LOC -o none
az containerapp env create -n $ENVNAME -g $RG -l $LOC -o none
# The app image is public on ghcr.io (private-registry pulls are not supported on
# this "express" environment type), so the app needs no registry login at all.
az containerapp create -n $APP -g $RG --environment $ENVNAME \
  --image ghcr.io/alishaahmedshamsi/road-damage-ai:v2 \
  --target-port 7860 --ingress external \
  --cpu 1 --memory 2Gi --min-replicas 1 --max-replicas 1 \
  --env-vars GITHUB_REPO=$REPO -o none

# Identity GitHub Actions logs in as (federated, so no secret to copy)
az identity create -n road-damage-github -g $RG -o none
CLIENT_ID=$(az identity show -n road-damage-github -g $RG --query clientId -o tsv)
PRINCIPAL_ID=$(az identity show -n road-damage-github -g $RG --query principalId -o tsv)
az identity federated-credential create -n github-main --identity-name road-damage-github -g $RG \
  --issuer https://token.actions.githubusercontent.com \
  --subject repo:$REPO:ref:refs/heads/main --audiences api://AzureADTokenExchange -o none
# GitHub now also sends a subject with numeric owner and repo ids
az identity federated-credential create -n github-main-ids --identity-name road-damage-github -g $RG \
  --issuer https://token.actions.githubusercontent.com \
  --subject "repo:alishaahmedshamsi@88204418/road-damage-ai@1485576846:ref:refs/heads/main" \
  --audiences api://AzureADTokenExchange -o none
RG_ID=$(az group show -n $RG --query id -o tsv)
sleep 20
az role assignment create --assignee-object-id $PRINCIPAL_ID --assignee-principal-type ServicePrincipal \
  --role Contributor --scope $RG_ID -o none

echo
echo "===== Copy these 4 lines back to Claude ====="
echo "AZURE_CLIENT_ID=$CLIENT_ID"
echo "AZURE_TENANT_ID=$(az account show --query tenantId -o tsv)"
echo "AZURE_SUBSCRIPTION_ID=$(az account show --query id -o tsv)"
echo "APP_URL=https://$(az containerapp show -n $APP -g $RG --query properties.configuration.ingress.fqdn -o tsv)"

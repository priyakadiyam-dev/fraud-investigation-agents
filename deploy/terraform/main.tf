# Image registry and a pod role that may only call one Bedrock model.
# Assumes an existing EKS cluster with an OIDC provider.
terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

variable "region" {
  type    = string
  default = "us-east-1"
}

variable "namespace" {
  type    = string
  default = "default"
}

variable "oidc_provider_arn" {
  type = string
}

variable "oidc_provider_host" {
  type        = string
  description = "OIDC issuer without https://"
}

variable "bedrock_model_arn" {
  type        = string
  description = "The only model the service may call"
}

provider "aws" {
  region = var.region
}

resource "aws_ecr_repository" "app" {
  name                 = "fraud-investigation-agents"
  image_tag_mutability = "IMMUTABLE"
  image_scanning_configuration {
    scan_on_push = true
  }
}

data "aws_iam_policy_document" "trust" {
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]
    principals {
      type        = "Federated"
      identifiers = [var.oidc_provider_arn]
    }
    condition {
      test     = "StringEquals"
      variable = "${var.oidc_provider_host}:sub"
      values   = ["system:serviceaccount:${var.namespace}:fraudops"]
    }
    condition {
      test     = "StringEquals"
      variable = "${var.oidc_provider_host}:aud"
      values   = ["sts.amazonaws.com"]
    }
  }
}

data "aws_iam_policy_document" "bedrock" {
  statement {
    actions   = ["bedrock:InvokeModel"]
    resources = [var.bedrock_model_arn]
  }
}

resource "aws_iam_role" "app" {
  name               = "fraudops"
  assume_role_policy = data.aws_iam_policy_document.trust.json
}

resource "aws_iam_role_policy" "bedrock" {
  name   = "invoke-one-model"
  role   = aws_iam_role.app.id
  policy = data.aws_iam_policy_document.bedrock.json
}

output "role_arn" {
  value = aws_iam_role.app.arn
}

output "repository_url" {
  value = aws_ecr_repository.app.repository_url
}

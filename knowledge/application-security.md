# Application Security Basics

## Authentication
Authentication verifies the identity of a user or service.
Use strong authentication mechanisms and protect credentials.

## Authorization
Authorization determines what an authenticated identity can access.
Apply least privilege and deny access by default.

## Kubernetes RBAC
Kubernetes RBAC controls access to Kubernetes API resources.
Roles define permissions within a namespace.
ClusterRoles define permissions across the cluster.
RoleBindings grant Roles to subjects within a namespace.
ClusterRoleBindings grant ClusterRoles across the cluster.

## DevSecOps
DevSecOps integrates security into the software delivery lifecycle.
Use static analysis, dependency scanning, container scanning,
and infrastructure-as-code policy checks in CI/CD pipelines.

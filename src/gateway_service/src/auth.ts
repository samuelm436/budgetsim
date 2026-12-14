/**
 * GovSim AI — Authentication & Identity Helpers
 *
 * Quick Map:
 * - Password Security  : Bcrypt hashing (`hashPassword`) and verification (`verifyPassword`) for local accounts.
 * - Session Tokens     : Signs & verifies 7-day JWTs (`signUserToken`) storing user id, email, tier, and role.
 * - Keycloak OIDC      : Links external SSO logins into local SQLite records via `syncExternalUser`.
 * - Route Hooks        : `optionalAuthHook` (allows guests + tracks IP), `requireAuthHook`, `requireAdminHook`.
 */

import crypto from "crypto";
import jwt from "jsonwebtoken";
import bcrypt from "bcryptjs";
import { FastifyRequest, FastifyReply } from "fastify";
import {
  UserRecord,
  UserTier,
  findUserByEmail,
  findUserById,
  findUserByProvider,
  createUser,
  updateUserTier,
  cleanClientIp,
} from "./db";

const JWT_SECRET = process.env.JWT_SECRET || "govsim-ai-secret-key-2027-change-in-production";
const JWT_EXPIRES_IN = "7d";

export interface AuthTokenPayload {
  userId: string;
  email: string;
  name: string;
  tier: UserTier;
  role: string;
  provider: string;
  iat?: number;
  exp?: number;
}

export interface AuthenticatedUser {
  id: string;
  email: string;
  name: string;
  tier: UserTier;
  role: string;
  provider: string;
}

// Extend FastifyRequest type to include optional authenticated user
declare module "fastify" {
  interface FastifyRequest {
    user?: AuthenticatedUser | null;
    clientIdentifier?: string;
    clientIp?: string;
  }
}

/**
 * Signs a JWT for a local or provisioned user
 */
export function signUserToken(user: UserRecord): string {
  const payload: AuthTokenPayload = {
    userId: user.id,
    email: user.email,
    name: user.name,
    tier: user.tier,
    role: user.role,
    provider: user.auth_provider,
  };
  return jwt.sign(payload, JWT_SECRET, { expiresIn: JWT_EXPIRES_IN });
}

/**
 * Validates a password against its bcrypt hash
 */
export async function verifyPassword(password: string, hash: string): Promise<boolean> {
  return bcrypt.compare(password, hash);
}

/**
 * Hashes a plaintext password
 */
export async function hashPassword(password: string): Promise<string> {
  const salt = await bcrypt.genSalt(10);
  return bcrypt.hash(password, salt);
}

/**
 * Resolves or auto-provisions a user from Keycloak / Social payload
 */
export function syncExternalUser(external: {
  email: string;
  name: string;
  provider: "keycloak" | "google" | "apple";
  providerId: string;
  tier?: UserTier;
}): UserRecord {
  // Check by provider ID first
  let user = findUserByProvider(external.provider, external.providerId);
  if (user) {
    if (external.tier && user.tier !== external.tier) {
      updateUserTier(user.id, external.tier);
      user.tier = external.tier;
    }
    return user;
  }

  // Check by email
  user = findUserByEmail(external.email);
  if (user) {
    if (external.tier && user.tier !== external.tier) {
      updateUserTier(user.id, external.tier);
      user.tier = external.tier;
    }
    return user;
  }

  // Create new user in SQLite
  const newId = crypto.randomUUID();
  return createUser({
    id: newId,
    email: external.email,
    name: external.name || external.email.split("@")[0],
    tier: external.tier || "free",
    role: "user",
    auth_provider: external.provider,
    auth_provider_id: external.providerId,
  });
}

/**
 * Verifies incoming Bearer Token:
 * Handles either GovSim internal JWT or external Keycloak / OpenID Connect JWT.
 */
export async function parseAndVerifyToken(token: string): Promise<AuthenticatedUser | null> {
  try {
    // 1. Verify internal HS256 JWT signed by GovSim Gateway
    const decoded = jwt.verify(token, JWT_SECRET) as AuthTokenPayload;
    if (decoded && decoded.userId) {
      const user = findUserById(decoded.userId);
      if (user) {
        return {
          id: user.id,
          email: user.email,
          name: user.name,
          tier: user.tier,
          role: user.role,
          provider: user.auth_provider,
        };
      }
    }
  } catch {
    // Not a local JWT or expired; fall through to live Keycloak OIDC UserInfo verification
  }

  // 2. Cryptographically delegate verification to Keycloak's OIDC UserInfo endpoint
  const keycloakUrl = process.env.KEYCLOAK_URL || "http://localhost:8080";
  const keycloakRealm = process.env.KEYCLOAK_REALM || "govsim";
  try {
    const userInfoRes = await fetch(
      `${keycloakUrl}/realms/${keycloakRealm}/protocol/openid-connect/userinfo`,
      {
        headers: { Authorization: `Bearer ${token}` },
        signal: AbortSignal.timeout(3000),
      }
    );
    if (userInfoRes.ok) {
      const info = (await userInfoRes.json()) as any;
      if (info && info.sub) {
        const unverified = (jwt.decode(token) as any) || {};
        const email =
          info.email ||
          `${info.preferred_username || info.sub}@keycloak.local`;
        const name =
          info.name || info.preferred_username || "Keycloak User";
        const providerId = String(info.sub);

        const roles: string[] =
          info.realm_access?.roles || unverified.realm_access?.roles || [];
        let tier: UserTier = "free";
        if (roles.includes("pro") || roles.includes("tier_pro") || roles.includes("journalist")) {
          tier = "pro";
        } else if (roles.includes("business") || roles.includes("enterprise") || roles.includes("expert")) {
          tier = "expert";
        }

        const user = syncExternalUser({
          email,
          name,
          provider: "keycloak",
          providerId,
          tier,
        });

        return {
          id: user.id,
          email: user.email,
          name: user.name,
          tier: user.tier,
          role: user.role,
          provider: "keycloak",
        };
      }
    }
  } catch (kcErr) {
    console.warn("[Auth] Keycloak UserInfo verification failed:", kcErr);
  }

  return null;
}

/**
 * Middleware: Attaches user if valid token is provided, otherwise leaves as Guest.
 */
export async function optionalAuthHook(request: FastifyRequest, _reply: FastifyReply): Promise<void> {
  const rawIp =
    (request.headers["x-forwarded-for"] as string)?.split(",")[0].trim() ||
    request.socket.remoteAddress ||
    "127.0.0.1";
  const clientIp = cleanClientIp(rawIp);
  request.clientIp = clientIp;

  const authHeader = request.headers.authorization;
  let token: string | null = null;

  if (authHeader && authHeader.startsWith("Bearer ")) {
    token = authHeader.substring(7).trim();
  } else if ((request.query as any)?.access_token) {
    token = (request.query as any).access_token;
  }

  if (token) {
    const authUser = await parseAndVerifyToken(token);
    if (authUser) {
      request.user = authUser;
      request.clientIdentifier = `user:${authUser.id}`;
      return;
    }
  }

  request.user = null;
  request.clientIdentifier = `guest_ip:${clientIp}`;
}

function createAuthError(statusCode: number, code: string, message: string): Error & { statusCode: number; code: string } {
  const err = new Error(message) as Error & { statusCode: number; code: string };
  err.statusCode = statusCode;
  err.code = code;
  return err;
}

/**
 * Middleware: Requires the user to be logged in. Throws 401 to halt route execution.
 */
export async function requireAuthHook(request: FastifyRequest, reply: FastifyReply): Promise<void> {
  await optionalAuthHook(request, reply);
  if (!request.user) {
    throw createAuthError(
      401,
      "UNAUTHORIZED",
      "Authentication required. Please sign in and provide a valid Bearer JWT."
    );
  }
}

/**
 * Middleware: Requires the user to have administrator role. Throws 401/403 to halt route execution.
 */
export async function requireAdminHook(request: FastifyRequest, reply: FastifyReply): Promise<void> {
  await optionalAuthHook(request, reply);
  if (!request.user) {
    throw createAuthError(
      401,
      "UNAUTHORIZED",
      "Sign in with your administrator account to access this control."
    );
  }

  if (request.user.role !== "admin") {
    throw createAuthError(
      403,
      "FORBIDDEN",
      "Administrator role required to access this protected endpoint."
    );
  }
}

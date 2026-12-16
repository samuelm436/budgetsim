/**
 * GovSim AI — SQLite Persistence Layer (`src/data/govsim.sqlite3`)
 *
 * Quick Map of Tables Managed Here:
 * - `users`                 : Registered user accounts, bcrypt password hashes, tier (`free`/`pro`/`expert`), role, OIDC link.
 * - `saved_scenarios`       : User-saved DE & ES budget snapshots (summary JSON + applied proposal list).
 * - `user_active_state`     : Auto-saved workspace state stored on logout so signed-in users never lose unsaved reforms.
 * - `daily_usage`           : Per-UTC-day usage counters (`query_count`, `pro_query_count`, `normal_query_count`).
 * - `guest_usage_transfers` : Ensures guest quota usage transfers once (idempotently) when a guest signs in.
 * - `app_settings`          : Runtime admin configuration such as `active_model` and optional `openai_api_key`.
 */

import fs from "fs";
import path from "path";
import Database, { Database as SqliteDatabase } from "better-sqlite3";

export type UserTier = "guest" | "free" | "pro" | "expert";

export function normalizeTier(tier: string | null | undefined): UserTier {
  if (!tier) return "free";
  const t = tier.toLowerCase().trim();
  if (t === "expert" || t === "business") return "expert";
  if (t === "pro") return "pro";
  if (t === "guest") return "guest";
  return "free";
}

export interface UserRecord {
  id: string;
  email: string;
  password_hash: string | null;
  name: string;
  tier: UserTier;
  role: string;
  auth_provider: "local" | "keycloak" | "google" | "apple";
  auth_provider_id: string | null;
  created_at: string;
  updated_at: string;
}

export interface SavedScenarioRecord {
  id: string;
  user_id: string;
  country_code?: string;
  title: string;
  description: string;
  tags: string[];
  applied_reforms_count: number;
  active_summary: any;
  active_bar_chart: any;
  active_sankey_graph: any;
  applied_proposals: any[];
  created_at: string;
  updated_at: string;
}

export interface UsageCheckResult {
  allowed: boolean;
  tier: UserTier;
  is_pro_query: boolean;
  current_count: number;
  max_limit: number;
  pro_queries_used: number;
  pro_queries_max: number;
  pro_queries_remaining: number;
  normal_queries_used: number;
  normal_queries_max: number;
  normal_queries_remaining: number;
  remaining: number;
  reset_in_hours: number;
  message?: string;
}

// Tier limits definition
export const TIER_LIMITS: Record<
  UserTier,
  {
    daily_queries: number;
    daily_pro_queries: number;
    daily_normal_queries: number;
    max_saves: number;
    label: string;
  }
> = {
  guest: {
    daily_queries: 3,
    daily_pro_queries: 0,
    daily_normal_queries: 3,
    max_saves: 0,
    label: "Guest",
  },
  free: {
    daily_queries: 10,
    daily_pro_queries: 0,
    daily_normal_queries: 10,
    max_saves: 5,
    label: "Free Tier",
  },
  pro: {
    daily_queries: 100, // 20 Pro + 80 Normal
    daily_pro_queries: 20,
    daily_normal_queries: 80,
    max_saves: Infinity,
    label: "Pro Tier",
  },
  expert: {
    daily_queries: Infinity,
    daily_pro_queries: 100,
    daily_normal_queries: Infinity,
    max_saves: Infinity,
    label: "Expert Tier",
  },
};

function resolveDatabasePath(): string {
  if (process.env.DB_PATH) {
    const customDir = path.dirname(process.env.DB_PATH);
    if (!fs.existsSync(customDir)) {
      fs.mkdirSync(customDir, { recursive: true });
    }
    return process.env.DB_PATH;
  }

  // Look for ./data relative to current working directory or parent
  const primaryDir = path.resolve(process.cwd(), "data");
  const parentDir = path.resolve(process.cwd(), "../data");

  const targetDir = fs.existsSync(parentDir) ? parentDir : primaryDir;
  if (!fs.existsSync(targetDir)) {
    fs.mkdirSync(targetDir, { recursive: true });
  }

  return path.join(targetDir, "govsim.sqlite3");
}

const dbPath = resolveDatabasePath();
console.log(`[Database] Initializing GovSim SQLite database at: ${dbPath}`);

export const db: SqliteDatabase = new Database(dbPath);

export const ADMIN_EMAILS = ["samuelmartin.nh16@gmail.com"];

export function isAdminEmail(email: string): boolean {
  return ADMIN_EMAILS.includes(email.toLowerCase().trim());
}

export function getSetting(key: string, defaultValue: string = ""): string {
  try {
    const row = db.prepare("SELECT value FROM app_settings WHERE key = ?").get(key) as any;
    return row?.value || defaultValue;
  } catch {
    return defaultValue;
  }
}

export function setSetting(key: string, value: string): void {
  const now = new Date().toISOString();
  db.prepare(`
    INSERT INTO app_settings (key, value, updated_at)
    VALUES (?, ?, ?)
    ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
  `).run(key, value, now);
}

// Enable foreign keys and configurable journal mode (WAL default; DELETE fallback for shared mounts)
db.pragma("foreign_keys = ON");
const journalMode = (process.env.SQLITE_JOURNAL_MODE || "WAL").toUpperCase();
try {
  db.pragma(`journal_mode = ${journalMode}`);
} catch {
  db.pragma("journal_mode = DELETE");
}

// Initialize Database Schemas
export function initDatabase(): void {
  db.exec(`
    CREATE TABLE IF NOT EXISTS users (
      id TEXT PRIMARY KEY,
      email TEXT UNIQUE NOT NULL,
      password_hash TEXT,
      name TEXT NOT NULL,
      tier TEXT DEFAULT 'free',
      role TEXT DEFAULT 'user',
      auth_provider TEXT DEFAULT 'local',
      auth_provider_id TEXT,
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS app_settings (
      key TEXT PRIMARY KEY,
      value TEXT NOT NULL,
      updated_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS daily_usage (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      identifier TEXT NOT NULL,
      date_utc TEXT NOT NULL,
      query_count INTEGER DEFAULT 0,
      last_query_at TEXT NOT NULL,
      UNIQUE(identifier, date_utc)
    );

    CREATE INDEX IF NOT EXISTS idx_daily_usage_lookup ON daily_usage(identifier, date_utc);

    CREATE TABLE IF NOT EXISTS saved_scenarios (
      id TEXT PRIMARY KEY,
      user_id TEXT NOT NULL,
      title TEXT NOT NULL,
      description TEXT DEFAULT '',
      tags TEXT DEFAULT '[]',
      active_summary TEXT NOT NULL,
      active_bar_chart TEXT NOT NULL,
      active_sankey_graph TEXT DEFAULT '{}',
      applied_proposals TEXT NOT NULL,
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL,
      FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
    );

    CREATE INDEX IF NOT EXISTS idx_saved_scenarios_user ON saved_scenarios(user_id);

    CREATE TABLE IF NOT EXISTS user_active_state (
      user_id TEXT PRIMARY KEY,
      active_summary TEXT,
      active_bar_chart TEXT,
      active_sankey_graph TEXT,
      applied_proposals TEXT NOT NULL DEFAULT '[]',
      updated_at TEXT NOT NULL,
      FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS guest_usage_transfers (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      guest_ip TEXT NOT NULL,
      user_id TEXT NOT NULL,
      date_utc TEXT NOT NULL,
      queries_transferred INTEGER NOT NULL,
      transferred_at TEXT NOT NULL
    );

    CREATE INDEX IF NOT EXISTS idx_guest_usage_transfers_lookup ON guest_usage_transfers(guest_ip, user_id, date_utc);
  `);

  // Ensure daily_usage columns for pro_query_count and normal_query_count exist
  try {
    db.exec("ALTER TABLE daily_usage ADD COLUMN pro_query_count INTEGER DEFAULT 0");
  } catch {}
  try {
    db.exec("ALTER TABLE daily_usage ADD COLUMN normal_query_count INTEGER DEFAULT 0");
  } catch {}
  try {
    db.exec("ALTER TABLE saved_scenarios ADD COLUMN country_code TEXT DEFAULT 'DE'");
  } catch {}

  // Migrate legacy 'business' tiers to 'expert'
  try {
    db.exec("UPDATE users SET tier = 'expert' WHERE tier = 'business'");
  } catch {}

  // Ensure default active_model is set to a valid model in the current lineup
  const validModels = ["gpt-6-luna", "gpt-6.2-sol", "gemini-4-hydrogen", "gemini-4-neon"];
  const currentModel = getSetting("active_model");
  if (!currentModel || !validModels.includes(currentModel)) {
    setSetting("active_model", "gpt-6-luna");
  }

  // Ensure samuelmartin.nh16@gmail.com is always role = 'admin' and tier = 'expert'
  for (const adminEmail of ADMIN_EMAILS) {
    db.prepare(`
      UPDATE users SET role = 'admin', tier = 'expert' WHERE LOWER(email) = ?
    `).run(adminEmail.toLowerCase());
  }

  console.log("[Database] GovSim database schemas verified and initialized successfully.");
}

// Run schema initialization immediately
initDatabase();

// ============================================================================
// User Operations
// ============================================================================

export function findUserByEmail(email: string): UserRecord | null {
  const row = db.prepare("SELECT * FROM users WHERE email = ?").get(email.toLowerCase().trim()) as any;
  if (!row) return null;
  const user = row as UserRecord;
  if (isAdminEmail(user.email)) {
    user.role = "admin";
    user.tier = "expert";
  } else {
    user.tier = normalizeTier(user.tier);
  }
  return user;
}

export function findUserById(id: string): UserRecord | null {
  const row = db.prepare("SELECT * FROM users WHERE id = ?").get(id) as any;
  if (!row) return null;
  const user = row as UserRecord;
  if (isAdminEmail(user.email)) {
    user.role = "admin";
    user.tier = "expert";
  } else {
    user.tier = normalizeTier(user.tier);
  }
  return user;
}

export function findUserByProvider(provider: string, providerId: string): UserRecord | null {
  const row = db
    .prepare("SELECT * FROM users WHERE auth_provider = ? AND auth_provider_id = ?")
    .get(provider, providerId) as any;
  if (!row) return null;
  const user = row as UserRecord;
  if (isAdminEmail(user.email)) {
    user.role = "admin";
    user.tier = "expert";
  } else {
    user.tier = normalizeTier(user.tier);
  }
  return user;
}

export function createUser(user: {
  id: string;
  email: string;
  password_hash?: string | null;
  name: string;
  tier?: UserTier;
  role?: string;
  auth_provider?: "local" | "keycloak" | "google" | "apple";
  auth_provider_id?: string | null;
}): UserRecord {
  const now = new Date().toISOString();
  const emailNorm = user.email.toLowerCase().trim();
  const isAdmin = isAdminEmail(emailNorm);
  const newUser: UserRecord = {
    id: user.id,
    email: emailNorm,
    password_hash: user.password_hash || null,
    name: user.name,
    tier: isAdmin ? "expert" : normalizeTier(user.tier),
    role: isAdmin ? "admin" : user.role || "user",
    auth_provider: user.auth_provider || "local",
    auth_provider_id: user.auth_provider_id || null,
    created_at: now,
    updated_at: now,
  };

  db.prepare(`
    INSERT INTO users (id, email, password_hash, name, tier, role, auth_provider, auth_provider_id, created_at, updated_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    newUser.id,
    newUser.email,
    newUser.password_hash,
    newUser.name,
    newUser.tier,
    newUser.role,
    newUser.auth_provider,
    newUser.auth_provider_id,
    newUser.created_at,
    newUser.updated_at
  );

  return newUser;
}

export function updateUserTier(userId: string, tier: string): void {
  const norm = normalizeTier(tier);
  const now = new Date().toISOString();
  db.prepare("UPDATE users SET tier = ?, updated_at = ? WHERE id = ?").run(norm, now, userId);
}

// ============================================================================
// Tier Limit & Rate Limiting Enforcement
// ============================================================================

export function checkAndIncrementUsage(
  identifier: string,
  rawTier: UserTier,
  isProQuery: boolean = false,
  cost: number = 1
): UsageCheckResult {
  const now = new Date();
  const dateUtc = now.toISOString().slice(0, 10); // YYYY-MM-DD
  const tier = normalizeTier(rawTier);
  const limits = TIER_LIMITS[tier] || TIER_LIMITS.free;

  // Calculate hours until midnight UTC reset
  const midnightUtc = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate() + 1));
  const resetInHours = Math.max(1, Math.ceil((midnightUtc.getTime() - now.getTime()) / (1000 * 60 * 60)));

  // Daily UTC tracking for all tiers
  const lookupDate = dateUtc;

  const existing = db
    .prepare(
      "SELECT query_count, pro_query_count, normal_query_count FROM daily_usage WHERE identifier = ? AND date_utc = ?"
    )
    .get(identifier, lookupDate) as
    | { query_count: number; pro_query_count?: number; normal_query_count?: number }
    | undefined;

  const currentTotal = existing ? (existing.query_count || 0) : 0;
  const currentPro = existing ? (existing.pro_query_count || 0) : 0;
  const currentNormal = existing ? (existing.normal_query_count || 0) : 0;

  // Check Pro Query permissions (Only Pro and Expert can run Pro/premium queries)
  if (isProQuery && (tier === "guest" || tier === "free")) {
    return {
      allowed: false,
      tier,
      is_pro_query: true,
      current_count: currentTotal,
      max_limit: limits.daily_queries,
      pro_queries_used: currentPro,
      pro_queries_max: 0,
      pro_queries_remaining: 0,
      normal_queries_used: currentNormal,
      normal_queries_max: limits.daily_normal_queries,
      normal_queries_remaining: Math.max(0, limits.daily_normal_queries - currentNormal),
      remaining: Math.max(0, limits.daily_queries - currentTotal),
      reset_in_hours: resetInHours,
      message:
        "Premium models (GPT-6.2-Sol, Gemini 4 Neon), High reasoning, and live Web Search require a Pro or Expert account.",
    };
  }

  // Check specific quota limits
  if (tier === "guest") {
    if (currentTotal + cost > 3) {
      return {
        allowed: false,
        tier,
        is_pro_query: false,
        current_count: currentTotal,
        max_limit: 3,
        pro_queries_used: 0,
        pro_queries_max: 0,
        pro_queries_remaining: 0,
        normal_queries_used: currentTotal,
        normal_queries_max: 3,
        normal_queries_remaining: 0,
        remaining: 0,
        reset_in_hours: resetInHours,
        message: "Guest daily simulation limit reached. Create a free account in 5 seconds for higher daily capacity and automatic draft saving!",
      };
    }
  } else if (tier === "free") {
    if (currentTotal + cost > 10) {
      return {
        allowed: false,
        tier,
        is_pro_query: false,
        current_count: currentTotal,
        max_limit: 10,
        pro_queries_used: 0,
        pro_queries_max: 0,
        pro_queries_remaining: 0,
        normal_queries_used: currentTotal,
        normal_queries_max: 10,
        normal_queries_remaining: 0,
        remaining: 0,
        reset_in_hours: resetInHours,
        message: "Free daily simulation quota reached. Quota resets at 00:00 UTC, or upgrade to Pro for higher capacity and premium models.",
      };
    }
  } else if (tier === "pro") {
    if (isProQuery) {
      if (currentPro + cost > 20) {
        return {
          allowed: false,
          tier,
          is_pro_query: true,
          current_count: currentTotal,
          max_limit: 20,
          pro_queries_used: currentPro,
          pro_queries_max: 20,
          pro_queries_remaining: 0,
          normal_queries_used: currentNormal,
          normal_queries_max: 80,
          normal_queries_remaining: Math.max(0, 80 - currentNormal),
          remaining: Math.max(0, 80 - currentNormal),
          reset_in_hours: resetInHours,
          message: "Daily premium simulation quota reached. You can continue using standard models without Web Search today, or upgrade to Expert for higher capacity.",
        };
      }
    } else {
      if (currentNormal + cost > 80) {
        return {
          allowed: false,
          tier,
          is_pro_query: false,
          current_count: currentTotal,
          max_limit: 80,
          pro_queries_used: currentPro,
          pro_queries_max: 20,
          pro_queries_remaining: Math.max(0, 20 - currentPro),
          normal_queries_used: currentNormal,
          normal_queries_max: 80,
          normal_queries_remaining: 0,
          remaining: Math.max(0, 20 - currentPro),
          reset_in_hours: resetInHours,
          message: "Daily standard simulation quota reached. Quota resets at 00:00 UTC.",
        };
      }
    }
  } else if (tier === "expert") {
    if (isProQuery) {
      if (currentPro + cost > 100) {
        return {
          allowed: false,
          tier,
          is_pro_query: true,
          current_count: currentTotal,
          max_limit: 100,
          pro_queries_used: currentPro,
          pro_queries_max: 100,
          pro_queries_remaining: 0,
          normal_queries_used: currentNormal,
          normal_queries_max: Infinity,
          normal_queries_remaining: Infinity,
          remaining: Infinity,
          reset_in_hours: resetInHours,
          message: "Daily premium simulation quota reached. Standard models without Web Search remain available today.",
        };
      }
    }
    // Expert Normal queries are unlimited
  }

  // Atomically increment
  const addPro = isProQuery ? cost : 0;
  const addNormal = !isProQuery ? cost : 0;
  const nowIso = now.toISOString();

  db.prepare(`
    INSERT INTO daily_usage (identifier, date_utc, query_count, pro_query_count, normal_query_count, last_query_at)
    VALUES (?, ?, ?, ?, ?, ?)
    ON CONFLICT(identifier, date_utc) DO UPDATE SET
      query_count = query_count + excluded.query_count,
      pro_query_count = pro_query_count + excluded.pro_query_count,
      normal_query_count = normal_query_count + excluded.normal_query_count,
      last_query_at = excluded.last_query_at
  `).run(identifier, lookupDate, cost, addPro, addNormal, nowIso);

  const updatedTotal = currentTotal + cost;
  const updatedPro = currentPro + addPro;
  const updatedNormal = currentNormal + addNormal;

  const proMax = limits.daily_pro_queries;
  const normalMax = limits.daily_normal_queries;
  const proRemaining = Math.max(0, proMax - updatedPro);
  const normalRemaining = normalMax === Infinity ? Infinity : Math.max(0, normalMax - updatedNormal);
  const remaining = isProQuery ? proRemaining : normalRemaining;

  return {
    allowed: true,
    tier,
    is_pro_query: isProQuery,
    current_count: updatedTotal,
    max_limit: isProQuery ? proMax : normalMax,
    pro_queries_used: updatedPro,
    pro_queries_max: proMax,
    pro_queries_remaining: proRemaining,
    normal_queries_used: updatedNormal,
    normal_queries_max: normalMax,
    normal_queries_remaining: normalRemaining,
    remaining,
    reset_in_hours: resetInHours,
  };
}

export function getTodayUsage(
  identifier: string,
  rawTier: UserTier,
  isProQuery: boolean = false
): UsageCheckResult {
  const now = new Date();
  const dateUtc = now.toISOString().slice(0, 10);
  const tier = normalizeTier(rawTier);
  const limits = TIER_LIMITS[tier] || TIER_LIMITS.free;

  const midnightUtc = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate() + 1));
  const resetInHours = Math.max(1, Math.ceil((midnightUtc.getTime() - now.getTime()) / (1000 * 60 * 60)));

  const lookupDate = dateUtc;

  const existing = db
    .prepare(
      "SELECT query_count, pro_query_count, normal_query_count FROM daily_usage WHERE identifier = ? AND date_utc = ?"
    )
    .get(identifier, lookupDate) as
    | { query_count: number; pro_query_count?: number; normal_query_count?: number }
    | undefined;

  const currentTotal = existing ? (existing.query_count || 0) : 0;
  const currentPro = existing ? (existing.pro_query_count || 0) : 0;
  const currentNormal = existing ? (existing.normal_query_count || 0) : 0;

  const proMax = limits.daily_pro_queries;
  const normalMax = limits.daily_normal_queries;
  const proRemaining = Math.max(0, proMax - currentPro);
  const normalRemaining = normalMax === Infinity ? Infinity : Math.max(0, normalMax - currentNormal);
  const remaining = isProQuery ? proRemaining : normalRemaining;

  let allowed = true;
  if (isProQuery && (tier === "guest" || tier === "free")) {
    allowed = false;
  } else if (tier === "guest") {
    allowed = currentTotal < 3;
  } else if (tier === "free") {
    allowed = currentTotal < 10;
  } else if (tier === "pro") {
    allowed = isProQuery ? currentPro < 20 : currentNormal < 80;
  } else if (tier === "expert") {
    allowed = isProQuery ? currentPro < 100 : true;
  }

  return {
    allowed,
    tier,
    is_pro_query: isProQuery,
    current_count: currentTotal,
    max_limit: isProQuery ? proMax : normalMax,
    pro_queries_used: currentPro,
    pro_queries_max: proMax,
    pro_queries_remaining: proRemaining,
    normal_queries_used: currentNormal,
    normal_queries_max: normalMax,
    normal_queries_remaining: normalRemaining,
    remaining,
    reset_in_hours: resetInHours,
  };
}

export function cleanClientIp(ip: string | undefined): string {
  if (!ip) return "127.0.0.1";
  let cleaned = ip.split(",")[0].trim();
  if (cleaned.startsWith("::ffff:")) cleaned = cleaned.replace("::ffff:", "");
  if (cleaned === "::1") cleaned = "127.0.0.1";
  return cleaned;
}

/**
 * Transfers guest query usage incurred today from the guest IP to the authenticated user account,
 * reducing those queries from the user's daily quota.
 * Ensures the transfer is idempotent and applied only once per day.
 */
export function transferGuestUsageToUser(rawClientIp: string, userId: string): number {
  if (!rawClientIp || !userId) return 0;
  const clientIp = cleanClientIp(rawClientIp);
  const now = new Date();
  const dateUtc = now.toISOString().slice(0, 10);
  const guestIdentifier = `guest_ip:${clientIp}`;

  // Check if guest queries have already been transferred for this user or IP today
  const alreadyTransferred = db
    .prepare("SELECT queries_transferred FROM guest_usage_transfers WHERE (user_id = ? OR guest_ip = ?) AND date_utc = ?")
    .get(userId, clientIp, dateUtc) as { queries_transferred: number } | undefined;

  if (alreadyTransferred) {
    return 0;
  }

  // Check guest usage recorded for today on this IP
  const guestUsage = db
    .prepare("SELECT query_count, normal_query_count FROM daily_usage WHERE identifier = ? AND date_utc = ?")
    .get(guestIdentifier, dateUtc) as { query_count: number; normal_query_count?: number } | undefined;

  if (!guestUsage || (guestUsage.query_count || 0) <= 0) {
    return 0;
  }

  // When a guest uses queries (up to 3 queries), reduce these queries from the account
  const queriesToTransfer = Math.min(3, guestUsage.query_count || 0);
  if (queriesToTransfer <= 0) return 0;

  const userIdentifier = `user:${userId}`;
  const nowIso = now.toISOString();

  // Atomically increment user's daily usage so these queries are reduced from user's account
  db.prepare(`
    INSERT INTO daily_usage (identifier, date_utc, query_count, pro_query_count, normal_query_count, last_query_at)
    VALUES (?, ?, ?, 0, ?, ?)
    ON CONFLICT(identifier, date_utc) DO UPDATE SET
      query_count = query_count + excluded.query_count,
      normal_query_count = normal_query_count + excluded.normal_query_count,
      last_query_at = excluded.last_query_at
  `).run(userIdentifier, dateUtc, queriesToTransfer, queriesToTransfer, nowIso);

  // Record that transfer happened
  db.prepare(`
    INSERT INTO guest_usage_transfers (guest_ip, user_id, date_utc, queries_transferred, transferred_at)
    VALUES (?, ?, ?, ?, ?)
  `).run(clientIp, userId, dateUtc, queriesToTransfer, nowIso);

  console.log(`[Usage] Transferred ${queriesToTransfer} guest queries from IP ${clientIp} to user ${userId}`);
  return queriesToTransfer;
}

// ============================================================================
// Multi-Scenario Saves Operations (No JSON files required)
// ============================================================================

export function listUserScenarios(
  userId: string,
  tier: UserTier = "free"
): Array<{
  id: string;
  country_code: string;
  title: string;
  description: string;
  tags: string[];
  applied_reforms_count: number;
  can_revisit: boolean;
  created_at: string;
  updated_at: string;
}> {
  const rows = db
    .prepare(
      `SELECT id, country_code, title, description, tags, applied_proposals, created_at, updated_at 
       FROM saved_scenarios 
       WHERE user_id = ? 
       ORDER BY updated_at DESC`
    )
    .all(userId) as any[];

  const normalizedTier = normalizeTier(tier);

  return rows.map((r, index) => {
    let reformCount = 0;
    try {
      const proposals = JSON.parse(r.applied_proposals);
      reformCount = Array.isArray(proposals) ? proposals.length : 0;
    } catch {
      reformCount = 0;
    }

    let parsedTags: string[] = [];
    try {
      parsedTags = JSON.parse(r.tags || "[]");
    } catch {
      parsedTags = [];
    }

    // Free tier can only revisit the last 5 drafts; Pro and Expert can revisit all
    const canRevisit = normalizedTier === "pro" || normalizedTier === "expert" || index < 5;

    return {
      id: r.id,
      country_code: (r.country_code || "DE").toUpperCase(),
      title: r.title,
      description: r.description || "",
      tags: parsedTags,
      applied_reforms_count: reformCount,
      can_revisit: canRevisit,
      created_at: r.created_at,
      updated_at: r.updated_at,
    };
  });
}

export function getScenarioById(scenarioId: string, userId: string): SavedScenarioRecord | null {
  const row = db
    .prepare("SELECT * FROM saved_scenarios WHERE id = ? AND user_id = ?")
    .get(scenarioId, userId) as any;

  if (!row) return null;

  return {
    id: row.id,
    user_id: row.user_id,
    country_code: (row.country_code || "DE").toUpperCase(),
    title: row.title,
    description: row.description || "",
    tags: JSON.parse(row.tags || "[]"),
    applied_reforms_count: 0,
    active_summary: JSON.parse(row.active_summary || "{}"),
    active_bar_chart: JSON.parse(row.active_bar_chart || "{}"),
    active_sankey_graph: JSON.parse(row.active_sankey_graph || "{}"),
    applied_proposals: JSON.parse(row.applied_proposals || "[]"),
    created_at: row.created_at,
    updated_at: row.updated_at,
  };
}

export function countUserScenarios(userId: string): number {
  const row = db.prepare("SELECT COUNT(*) as count FROM saved_scenarios WHERE user_id = ?").get(userId) as {
    count: number;
  };
  return row ? row.count : 0;
}

export function saveNewScenario(scenario: {
  id: string;
  user_id: string;
  country_code?: string;
  title: string;
  description?: string;
  tags?: string[];
  active_summary: any;
  active_bar_chart: any;
  active_sankey_graph: any;
  applied_proposals: any[];
}): SavedScenarioRecord {
  const now = new Date().toISOString();
  const countryCode = (scenario.country_code || "DE").toUpperCase();
  const tagsJson = JSON.stringify(scenario.tags || []);
  const summaryJson = JSON.stringify(scenario.active_summary || {});
  const chartJson = JSON.stringify(scenario.active_bar_chart || {});
  const sankeyJson = JSON.stringify(scenario.active_sankey_graph || {});
  const proposalsJson = JSON.stringify(scenario.applied_proposals || []);

  db.prepare(`
    INSERT INTO saved_scenarios (
      id, user_id, country_code, title, description, tags, active_summary, active_bar_chart, active_sankey_graph, applied_proposals, created_at, updated_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    scenario.id,
    scenario.user_id,
    countryCode,
    scenario.title,
    scenario.description || "",
    tagsJson,
    summaryJson,
    chartJson,
    sankeyJson,
    proposalsJson,
    now,
    now
  );

  return {
    ...scenario,
    country_code: countryCode,
    description: scenario.description || "",
    tags: scenario.tags || [],
    applied_reforms_count: scenario.applied_proposals.length,
    created_at: now,
    updated_at: now,
  };
}

export function updateScenario(
  scenarioId: string,
  userId: string,
  updates: {
    title?: string;
    description?: string;
    active_summary?: any;
    active_bar_chart?: any;
    active_sankey_graph?: any;
    applied_proposals?: any[];
  }
): boolean {
  const existing = getScenarioById(scenarioId, userId);
  if (!existing) return false;

  const now = new Date().toISOString();
  const title = updates.title !== undefined ? updates.title : existing.title;
  const description = updates.description !== undefined ? updates.description : existing.description;
  const summaryJson =
    updates.active_summary !== undefined ? JSON.stringify(updates.active_summary) : JSON.stringify(existing.active_summary);
  const chartJson =
    updates.active_bar_chart !== undefined ? JSON.stringify(updates.active_bar_chart) : JSON.stringify(existing.active_bar_chart);
  const sankeyJson =
    updates.active_sankey_graph !== undefined
      ? JSON.stringify(updates.active_sankey_graph)
      : JSON.stringify(existing.active_sankey_graph);
  const proposalsJson =
    updates.applied_proposals !== undefined
      ? JSON.stringify(updates.applied_proposals)
      : JSON.stringify(existing.applied_proposals);

  db.prepare(`
    UPDATE saved_scenarios SET
      title = ?,
      description = ?,
      active_summary = ?,
      active_bar_chart = ?,
      active_sankey_graph = ?,
      applied_proposals = ?,
      updated_at = ?
    WHERE id = ? AND user_id = ?
  `).run(title, description, summaryJson, chartJson, sankeyJson, proposalsJson, now, scenarioId, userId);

  return true;
}

export function deleteScenario(scenarioId: string, userId: string): boolean {
  const result = db.prepare("DELETE FROM saved_scenarios WHERE id = ? AND user_id = ?").run(scenarioId, userId);
  return result.changes > 0;
}

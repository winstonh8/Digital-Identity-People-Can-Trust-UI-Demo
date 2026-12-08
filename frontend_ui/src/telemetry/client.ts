/**
 * Session API: start a monitored session after age verification, and end it.
 *
 * The server verifies age and supplies the comparison population. The browser
 * handles click and bet measurements, enrollment, and scoring locally.
 */

import { isOwnerProfile, type OwnerProfile } from './owner-scorer.ts';
import { importHmacKey, signOwnerPayload } from './signing.ts';

export type SessionCredentials = { userId: string; hmacSecret: string };
export type TelemetrySession = SessionCredentials & {
    profileKey: string;
    population: OwnerProfile[];
    alertThreshold: number;
    enrollmentBets: number;
    // Set only by the demo-video step monitor (NOTMARKED_DEMOVIDEOONLY), never by app.py.
    monitorReportUrl?: string;
};

const JSON_HEADERS = { 'Content-Type': 'application/json' };

/**
 * Open a session for a completed phone verification.
 *
 * Returns null when the backend refuses it (403: missing, expired or
 * unverified). Throws on any other failure, including network errors.
 */
export async function startTelemetrySession(
    verificationSessionId: string,
    token: string,
    fetchFn: typeof fetch = fetch,
): Promise<TelemetrySession | null | 'login-required'> {
    const response = await fetchFn('/api/session/start', {
        method: 'POST',
        headers: { ...JSON_HEADERS, Authorization: `Bearer ${token}` },
        body: JSON.stringify({ verification_session_id: verificationSessionId }),
    });

    if (response.status === 401) return 'login-required';
    if (response.status === 403) return null;
    if (response.status !== 200) throw new Error(`Session start failed (HTTP ${response.status}).`);
    const body = await response.json();

    if (typeof body.user_id !== 'string' || !body.user_id || typeof body.hmac_secret !== 'string' || !body.hmac_secret
        || typeof body.profile_key !== 'string' || !body.profile_key
        || !Array.isArray(body.population) || !body.population.length || !body.population.every(isOwnerProfile)
        || !Number.isFinite(body.alert_threshold) || !Number.isSafeInteger(body.enrollment_bets) || body.enrollment_bets < 1) {
        throw new Error('Session start returned an invalid monitoring configuration.');
    }
    return {
        userId: body.user_id,
        hmacSecret: body.hmac_secret,
        profileKey: body.profile_key,
        population: body.population,
        alertThreshold: body.alert_threshold,
        enrollmentBets: body.enrollment_bets,
        ...(typeof body.monitor_report_url === 'string' && body.monitor_report_url.startsWith('/api/')
            ? { monitorReportUrl: body.monitor_report_url } : {}),
    };
}

// End a session with a beacon, which still goes out while the page unloads.
// On a normal end (not re-verify), an optional saved owner profile may be sent
// so the server can privatize it and best-effort submit to population FL.
export function endTelemetrySession(
    session: SessionCredentials,
    reverify = false,
    beacon: (url: string, data: Blob) => boolean = navigator.sendBeacon.bind(navigator),
    profile: OwnerProfile | null = null,
): void {
    const signature = signOwnerPayload(importHmacKey(session.hmacSecret),
        `session-end:${session.userId}:${Number(reverify)}`);
    const body: Record<string, unknown> = { user_id: session.userId, reverify, signature };
    if (!reverify && profile && isOwnerProfile(profile)) {
        body.profile = profile;
    }
    const data = new Blob([JSON.stringify(body)], { type: 'application/json' });
    if (!beacon('/api/session/end', data)) {
        void fetch('/api/session/end', { method: 'POST', body: data, keepalive: true }).catch(() => {});
    }
}

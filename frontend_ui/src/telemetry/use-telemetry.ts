import { useCallback, useEffect, useRef, useState } from 'react';
import { clearAuthSession, readAuthSession } from '../lib/auth';
import { endTelemetrySession, startTelemetrySession, type TelemetrySession } from './client';
import { ClickTimer, controlOf, type OwnerAction } from './owner-telemetry';
import { LocalOwnerMonitor } from './local-owner-monitor';

export type TelemetryStatus = 'starting' | 'active' | 'stopped' | 'unverified' | 'signed-out';
type TelemetryState = { status: TelemetryStatus; reason: string; hasSavedProfile?: boolean };

// Written by age-verification.tsx when it creates the phone verification session.
export const VERIFICATION_STORAGE_KEY = 'safebet-verification-session';

const START_FAILED_REASON = 'Could not start monitoring. Is python app.py running?';
const PAGE_HIDDEN_REASON = 'Session ended because the page was closed. Reload to keep playing.';
const HANDOFF_REASON = 'Play no longer matches the owner profile. Verify your age again to continue.';

export function useTelemetry() {
    const [state, setState] = useState<TelemetryState>({ status: 'starting', reason: '' });
    const current = useRef<{ monitor: LocalOwnerMonitor; onHandoff: () => void } | null>(null);

    const record = useCallback((action: OwnerAction): boolean => {
        const session = current.current;
        if (!session) return false;
        if (session.monitor.record(action)) return true;
        session.onHandoff();
        return false;
    }, []);

    useEffect(() => {
        const auth = readAuthSession();
        if (!auth) {
            setState({ status: 'signed-out', reason: '' });
            return;
        }
        const verificationId = sessionStorage.getItem(VERIFICATION_STORAGE_KEY);
        if (!verificationId) {
            setState({ status: 'unverified', reason: '' });
            return;
        }

        let cancelled = false;
        let session: TelemetrySession | null = null;
        const clicks = new ClickTimer();
        const elementOf = (event: PointerEvent) => (event.target instanceof Element ? event.target : null);
        const onPointerDown = (event: PointerEvent) => {
            const control = controlOf(elementOf(event));
            if (control) clicks.press(control, event.timeStamp);
        };
        const onPointerUp = (event: PointerEvent) => {
            const action = clicks.release(controlOf(elementOf(event)), event.timeStamp);
            if (action) record(action);
        };
        const onPointerCancel = () => clicks.cancel();

        function finish(reverify = false) {
            document.removeEventListener('pointerdown', onPointerDown, true);
            document.removeEventListener('pointerup', onPointerUp, true);
            document.removeEventListener('pointercancel', onPointerCancel, true);
            const monitor = current.current?.monitor ?? null;
            monitor?.finish();
            // After finish(), a newly completed enrolment may have just been saved.
            const profile = (!reverify && monitor) ? monitor.getSavedProfile() : null;
            current.current = null;
            if (session) endTelemetrySession(session, reverify, undefined, profile);
            session = null;
        }

        function onPageHide() {
            cancelled = true;
            finish();
            setState(previous => previous.status === 'stopped' ? previous : { status: 'stopped', reason: PAGE_HIDDEN_REASON });
        }

        window.addEventListener('pagehide', onPageHide);
        startTelemetrySession(verificationId, auth.token).then(started => {
            if (cancelled) {
                if (started && started !== 'login-required') endTelemetrySession(started);
                return;
            }
            if (started === 'login-required') {
                clearAuthSession();
                sessionStorage.removeItem(VERIFICATION_STORAGE_KEY);
                setState({ status: 'signed-out', reason: '' });
                return;
            }
            if (!started) {
                sessionStorage.removeItem(VERIFICATION_STORAGE_KEY);
                setState({ status: 'unverified', reason: '' });
                return;
            }

            session = started;
            let storage: Storage | null = null;
            try { storage = window.localStorage; } catch { /* Enrollment can still run in memory. */ }
            const reportUrl = started.monitorReportUrl;
            const report = reportUrl
                ? (event: Record<string, unknown>) => {
                    void fetch(reportUrl, {
                        method: 'POST', keepalive: true, headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ user_id: started.userId, ...event }),
                    }).catch(() => {});
                }
                : undefined;
            const monitor = new LocalOwnerMonitor({ ...started, storage, visitId: started.userId, report });
            current.current = {
                monitor,
                onHandoff: () => {
                    sessionStorage.removeItem(VERIFICATION_STORAGE_KEY);
                    finish(true);
                    setState({ status: 'stopped', reason: HANDOFF_REASON });
                },
            };
            document.addEventListener('pointerdown', onPointerDown, true);
            document.addEventListener('pointerup', onPointerUp, true);
            document.addEventListener('pointercancel', onPointerCancel, true);
            setState({ status: 'active', reason: '', hasSavedProfile: monitor.hasSavedProfile });
        }).catch(() => {
            if (!cancelled) {
                finish();
                setState({ status: 'stopped', reason: START_FAILED_REASON });
            }
        });

        return () => {
            cancelled = true;
            window.removeEventListener('pagehide', onPageHide);
            finish();
        };
    }, [record]);

    const canPlay = useCallback(() => current.current !== null, []);
    const recordBet = useCallback((bet: number, balance: number) => record({ bet, balance }), [record]);
    return { ...state, canPlay, recordBet };
}

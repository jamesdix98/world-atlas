const wrapHour = h => ((h % 24) + 24) % 24;

export class AtlasClock {

    constructor(demoDaySeconds = 45) {
        this.demoDaySeconds = demoDaySeconds;
        this.lastWorldTime = null;
        this.targetHour = null;
        this.dirty = true;

        // Set false to use the original demo clock.
        this.useCalendaria = true;
    }

    get linked() {
        return this.useCalendaria &&
            !!game.modules.get("calendaria")?.active;
    }

    invalidate() {
        this.dirty = true;
    }

    readHour(worldTime) {

        const toHour = date => {
            if (date?.hour == null) return null;

            const h = Number(date.hour);
            const m = Number(date.minute ?? 0);
            const s = Number(date.second ?? 0);

            if (
                !Number.isFinite(h) ||
                !Number.isFinite(m) ||
                !Number.isFinite(s) ||
                h < 0 || h >= 24 ||
                m < 0 || m >= 60 ||
                s < 0 || s >= 60
            ) return null;

            return wrapHour(
                h + m / 60 + s / 3600
            );
        };

        // Prefer Calendaria's current date and time.
        try {
            const api =
                typeof CALENDARIA !== "undefined"
                    ? CALENDARIA.api
                    : null;

            const h = toHour(
                api?.getCurrentDateTime?.()
            );

            if (h !== null) return h;

        } catch (error) {
            // Fall back to Foundry's native calendar.
        }

        try {
            const h = toHour(
                game.time.calendar
                    ?.timeToComponents?.(worldTime)
            );

            if (h !== null) return h;

        } catch (error) {
            // Standard 24-hour fallback.
        }

        return wrapHour(worldTime / 3600);
    }

    sync(currentHour, snap = false) {

        if (!this.linked) return currentHour;

        const worldTime = game.time.worldTime;

        if (!Number.isFinite(worldTime)) {
            return currentHour;
        }

        const previousTime = this.lastWorldTime;

        if (
            snap ||
            this.dirty ||
            worldTime !== previousTime
        ) {
            this.targetHour = this.readHour(worldTime);
            this.lastWorldTime = worldTime;
            this.dirty = false;

            // Snap immediately on initial load or
            // after large jumps, such as long rests.
            if (
                snap ||
                previousTime === null ||
                Math.abs(worldTime - previousTime) >= 7200
            ) {
                return this.targetHour;
            }
        }

        return currentHour;
    }

    tick(currentHour, dt, demoRunning) {

        // Original demonstration mode.
        if (!this.linked) {
            return demoRunning
                ? wrapHour(
                    currentHour +
                    dt * 24 / this.demoDaySeconds
                )
                : currentHour;
        }

        const hour = this.sync(currentHour);

        if (!Number.isFinite(this.targetHour)) {
            return hour;
        }

        // Take the shortest route across midnight.
        const difference =
            wrapHour(this.targetHour - hour + 12) - 12;

        if (Math.abs(difference) < 0.00002) {
            return this.targetHour;
        }

        // Smooth visual movement between clock updates.
        const blend = 1 - Math.exp(
            -Math.max(0, dt) / 0.18
        );

        return wrapHour(
            hour + difference * blend
        );
    }
}
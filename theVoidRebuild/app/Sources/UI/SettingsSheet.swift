import SwiftUI

/// Quiet settings sheet: display name, share-by-default (default private), optional daily reminder.
struct SettingsSheet: View {
    @Environment(Engine.self) private var engine
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.dismiss) private var dismiss

    @State private var displayName: String = ""
    @State private var shareByDefault: Bool = VoidSettings.shareByDefault
    @State private var reminderEnabled: Bool = VoidSettings.reminderEnabled
    @State private var reminderTime: Date = Self.initialReminderDate()
    @State private var reminderNote: String?
    @State private var revertingReminder = false

    private var palette: VoidPalette { VoidPalette.forScheme(colorScheme) }

    var body: some View {
        VStack(spacing: 0) {
            SheetGrabber(palette: palette)

            HStack {
                Color.clear.frame(width: 52, height: 36)
                Spacer()
                Text("Settings")
                    .font(.system(size: 17, weight: .semibold))
                    .foregroundStyle(palette.ink)
                Spacer()
                Button("Done") {
                    dismiss()
                }
                .font(.system(size: 16, weight: .medium))
                .foregroundStyle(palette.mute)
                .frame(width: 52, height: 36, alignment: .trailing)
            }
            .padding(.horizontal, 20)
            .padding(.bottom, 16)

            ScrollView(.vertical, showsIndicators: false) {
                VStack(spacing: 14) {
                    // Display name
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Display name")
                            .font(.system(size: 13))
                            .foregroundStyle(palette.mute)

                        TextField(
                            "",
                            text: $displayName,
                            prompt: Text("Your name").foregroundStyle(palette.faint)
                        )
                        .font(.system(size: 17))
                        .foregroundStyle(palette.ink)
                        .tint(palette.ink)
                        .textInputAutocapitalization(.words)
                        .autocorrectionDisabled()
                        .padding(.horizontal, 14)
                        .frame(height: 46)
                        .background(palette.soft2, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                        .accessibilityIdentifier("settings.name")
                        .onChange(of: displayName) { _, newValue in
                            engine.displayName = newValue
                        }

                        Text("What friends see beside your shared dots.")
                            .font(.system(size: 12))
                            .foregroundStyle(palette.faint)
                    }
                    .padding(16)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(palette.soft, in: RoundedRectangle(cornerRadius: 20, style: .continuous))

                    // Share by default
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text("Share new dots by default")
                                .font(.system(size: 16))
                                .foregroundStyle(palette.ink)
                            Spacer()
                            Toggle("Share new dots by default", isOn: $shareByDefault)
                                .labelsHidden()
                                .tint(palette.mute)
                                .accessibilityIdentifier("settings.shareDefault")
                                .onChange(of: shareByDefault) { _, newValue in
                                    VoidSettings.shareByDefault = newValue
                                }
                        }

                        Text("Off keeps check-ins private unless you switch sharing on while tagging.")
                            .font(.system(size: 12))
                            .foregroundStyle(palette.faint)
                    }
                    .padding(16)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(palette.soft, in: RoundedRectangle(cornerRadius: 20, style: .continuous))

                    // Optional daily reminder
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            Text("Daily reminder")
                                .font(.system(size: 16))
                                .foregroundStyle(palette.ink)
                            Spacer()
                            Toggle("Daily reminder", isOn: $reminderEnabled)
                                .labelsHidden()
                                .tint(palette.mute)
                                .accessibilityIdentifier("settings.reminder")
                                .onChange(of: reminderEnabled) { _, enabled in
                                    handleReminderToggle(enabled)
                                }
                        }

                        if reminderEnabled {
                            HStack {
                                Text("Time")
                                    .font(.system(size: 15))
                                    .foregroundStyle(palette.mute)
                                Spacer()
                                DatePicker(
                                    "Reminder time",
                                    selection: $reminderTime,
                                    displayedComponents: .hourAndMinute
                                )
                                .labelsHidden()
                                .tint(palette.ink)
                                .onChange(of: reminderTime) { _, newDate in
                                    saveAndScheduleReminder(for: newDate)
                                }
                            }
                            .padding(.top, 2)
                        }

                        if let reminderNote {
                            Text(reminderNote)
                                .font(.system(size: 12))
                                .foregroundStyle(palette.mute)
                        } else {
                            Text("One quiet nudge a day. Off by default.")
                                .font(.system(size: 12))
                                .foregroundStyle(palette.faint)
                        }
                    }
                    .padding(16)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(palette.soft, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 28)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(palette.bg.ignoresSafeArea())
        .presentationDetents([.medium, .large])
        .presentationCornerRadius(30)
        .presentationDragIndicator(.hidden)
        .onAppear {
            displayName = engine.displayName
            shareByDefault = VoidSettings.shareByDefault
            reminderEnabled = VoidSettings.reminderEnabled
            reminderTime = Self.initialReminderDate()
        }
    }

    private func handleReminderToggle(_ enabled: Bool) {
        if revertingReminder {
            revertingReminder = false
            return
        }
        reminderNote = nil
        if enabled {
            let comps = Calendar.current.dateComponents([.hour, .minute], from: reminderTime)
            let hour = comps.hour ?? 20
            let minute = comps.minute ?? 0
            VoidSettings.reminderHour = hour
            VoidSettings.reminderMinute = minute
            Task {
                let scheduled = await ReminderScheduler.schedule(hour: hour, minute: minute)
                if scheduled {
                    VoidSettings.reminderEnabled = true
                } else {
                    VoidSettings.reminderEnabled = false
                    revertingReminder = true
                    reminderEnabled = false
                    reminderNote = "Notifications are off for void. Enable them in iOS Settings."
                }
            }
        } else {
            VoidSettings.reminderEnabled = false
            ReminderScheduler.cancel()
        }
    }

    private func saveAndScheduleReminder(for date: Date) {
        let comps = Calendar.current.dateComponents([.hour, .minute], from: date)
        let hour = comps.hour ?? 20
        let minute = comps.minute ?? 0
        VoidSettings.reminderHour = hour
        VoidSettings.reminderMinute = minute
        guard reminderEnabled else { return }
        Task {
            _ = await ReminderScheduler.schedule(hour: hour, minute: minute)
        }
    }

    private static func initialReminderDate() -> Date {
        var comps = DateComponents()
        comps.hour = VoidSettings.reminderHour
        comps.minute = VoidSettings.reminderMinute
        return Calendar.current.date(from: comps) ?? Date()
    }
}

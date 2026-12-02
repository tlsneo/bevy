//! Original macOS window-event delivery metadata, keyed by the real aggregate
//! Bevy MessageId. The native objects never become Send or Sync messages.

use std::collections::BTreeMap;

use bevy_ecs::{
    entity::Entity,
    message::{MessageId, Messages},
    prelude::{NonSendMut, Res},
};
use bevy_window::WindowEvent;
use winit::platform::macos::MacOSNativeInputOrigin;

/// Provenance of an actual converted or synthesized aggregate WindowEvent.
/// Absence of this record is not evidence of native input.
#[derive(Clone, Debug)]
pub enum MacOSWindowEventSource {
    /// An actual Winit window conversion, not a direct Bevy write.
    Winit {
        /// Original Bevy window selected in the Winit window map.
        window: Entity,
        /// Original responder facts when that Winit conversion is tagged.
        origin: Option<MacOSNativeInputOrigin>,
    },
    /// Bevy reconciled its existing modifier ledger at end of batch.
    ModifierReconciliation {
        /// Original window whose ledger was reconciled.
        window: Entity,
    },
    /// The aggregate keyboard-focus-loss notification.
    KeyboardFocusLost,
    /// A release synthesized from the original Bevy pressed-key ledger.
    FocusRelease {
        /// Window whose ledger was drained.
        window: Entity,
    },
}

/// Main-thread associations owned by the original Winit publisher until the
/// designated consumer takes them or the corresponding message is retired.
/// This is not another delivery queue: no message payload or cursor is stored.
#[derive(Default)]
pub struct MacOSWindowEventOrigins {
    origins: BTreeMap<MessageId<WindowEvent>, MacOSWindowEventSource>,
}

impl MacOSWindowEventOrigins {
    pub(crate) fn record(&mut self, id: MessageId<WindowEvent>, source: MacOSWindowEventSource) {
        assert!(
            self.origins.insert(id, source).is_none(),
            "message origin recorded twice"
        );
    }

    /// Read a source by the actual aggregate message identity.
    pub fn get(&self, id: MessageId<WindowEvent>) -> Option<&MacOSWindowEventSource> {
        self.origins.get(&id)
    }

    /// Transfer the particular source out of the publisher at consumption.
    /// Callers use the actual id returned by read_with_id, not inferred ids.
    /// This does not report whether a semantic operation succeeded.
    pub fn take(&mut self, id: MessageId<WindowEvent>) -> Option<MacOSWindowEventSource> {
        self.origins.remove(&id)
    }
}

pub(crate) fn retire_expired_origins(
    messages: Res<Messages<WindowEvent>>,
    mut origins: NonSendMut<MacOSWindowEventOrigins>,
) {
    origins
        .origins
        .retain(|id, _| messages.get_message(id.id).is_some());
}

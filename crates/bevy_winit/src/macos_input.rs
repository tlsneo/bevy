//! Original macOS window-event delivery metadata, keyed by the real aggregate
//! Bevy MessageId. The native objects never become Send or Sync messages.

use std::collections::BTreeMap;

use crate::{EventLoopProxyWrapper, WinitUserEvent, WINIT_WINDOWS};
use bevy_ecs::{
    entity::Entity,
    message::{MessageId, Messages},
    prelude::{NonSendMut, Res},
};
use bevy_window::WindowEvent;
use winit::platform::macos::{EventLoopProxyExtMacOS, MacOSNativeInputOrigin};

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
    /// Explicit application input published by the original ordered producer.
    ExplicitDirect {
        /// The original Bevy target.
        window: Entity,
        /// Winit's actual enqueue ordinal for the direct primitive.
        sequence: u64,
        /// Actual output position in that primitive.
        output_index: usize,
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

/// Private direct payload carried in the original Winit delivery, not a
/// second queue. Debug deliberately excludes text and key payloads.
#[derive(Clone, Default)]
pub struct DirectWindowEvents(pub(crate) Vec<WindowEvent>);

impl std::fmt::Debug for DirectWindowEvents {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectWindowEvents")
            .field("outputs", &self.0.len())
            .finish()
    }
}

impl EventLoopProxyWrapper {
    /// Submit an explicitly direct input primitive to the same original
    /// main-thread delivery order as native window events. The caller has
    /// already validated the aggregate payloads and target. This is a posted
    /// operation, not a semantic or release receipt. On refusal returns the
    /// original outputs without publishing any of them.
    pub fn queue_direct_window_input(
        &self,
        window: Entity,
        events: Vec<WindowEvent>,
    ) -> Result<(), Vec<WindowEvent>> {
        let Some(native_window) = WINIT_WINDOWS.with_borrow(|windows| {
            windows
                .get_window(window)
                .map(|actual| u64::from(actual.id()))
        }) else {
            return Err(events);
        };
        let event = WinitUserEvent::DirectWindowInput {
            window,
            native_window,
            events: DirectWindowEvents(events),
        };
        match self.0.queue_ordered_event(event) {
            Ok(()) => Ok(()),
            Err(winit::event_loop::EventLoopClosed(WinitUserEvent::DirectWindowInput {
                events,
                ..
            })) => Err(events.0),
            Err(_) => unreachable!("original direct input variant"),
        }
    }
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

//! Original macOS window-event delivery metadata, keyed by the real aggregate
//! Bevy MessageId. The native objects never become Send or Sync messages.

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use crate::{EventLoopProxyWrapper, WinitUserEvent, WINIT_WINDOWS};
use bevy_ecs::world::World;
use bevy_ecs::{
    entity::Entity,
    message::{MessageId, Messages},
    prelude::{NonSendMut, Res},
};
use bevy_window::{Window, WindowEvent};
use winit::dpi::{LogicalPosition, LogicalSize};
use winit::platform::macos::{
    EventLoopProxyExtMacOS, MacOSImeContext, MacOSImeEventFacts, MacOSNativeInputOrigin,
    MacOSOrderedEventReceipt, MacOSOrderedEventStatus, WindowExtMacOS,
};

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
    /// Original IME facts captured by Winit before its queued delivery.
    Ime {
        /// Original Bevy window selected by the converter.
        window: Entity,
        /// Actual producer association and terminal fact.
        facts: MacOSImeEventFacts,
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
pub struct DirectWindowEvents {
    pub(crate) events: Vec<WindowEvent>,
    pub(crate) publication: DirectPublication,
}

/// Actual disposition at the original Bevy publisher, not semantic application.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DirectWindowInputPublication {
    /// The accepted input has not yet completed publication.
    Pending,
    /// All actual aggregate message IDs, in primitive output order.
    Published(Vec<MessageId<WindowEvent>>),
    /// The original window retired before publication.
    TargetRetired,
    /// The original event loop ended before publication.
    Cancelled,
}

#[derive(Default)]
struct PublicationState {
    expected: usize,
    ids: Vec<MessageId<WindowEvent>>,
    terminal: Option<DirectWindowInputPublication>,
}

#[derive(Clone, Default)]
pub(crate) struct DirectPublication(Arc<Mutex<PublicationState>>);

impl DirectPublication {
    fn new(expected: usize) -> Self {
        Self(Arc::new(Mutex::new(PublicationState {
            expected,
            ids: Vec::with_capacity(expected),
            terminal: None,
        })))
    }

    pub(crate) fn pending(&self) -> bool {
        self.0.lock().unwrap().terminal.is_none()
    }

    pub(crate) fn publish(&self, id: MessageId<WindowEvent>) {
        let mut state = self.0.lock().unwrap();
        assert!(state.terminal.is_none());
        state.ids.push(id);
        if state.ids.len() == state.expected {
            let ids = std::mem::take(&mut state.ids);
            state.terminal = Some(DirectWindowInputPublication::Published(ids));
        }
    }

    pub(crate) fn retire(&self, disposition: DirectWindowInputPublication) {
        let mut state = self.0.lock().unwrap();
        if state.terminal.is_none() {
            assert!(
                state.ids.is_empty(),
                "cannot retire a partially published primitive"
            );
            state.terminal = Some(disposition);
        }
    }
}

/// Main-thread receipt of one original explicit input primitive.
pub struct DirectWindowInputReceipt {
    delivery: MacOSOrderedEventReceipt,
    publication: DirectPublication,
}

impl DirectWindowInputReceipt {
    /// The sequence allocated by the original Winit producer.
    pub fn sequence(&self) -> u64 {
        self.delivery.sequence()
    }

    /// Observe actual publication; no guessed IDs or inferred semantic success.
    pub fn publication(&self) -> DirectWindowInputPublication {
        if self.delivery.status() == MacOSOrderedEventStatus::Cancelled {
            return DirectWindowInputPublication::Cancelled;
        }
        self.publication
            .0
            .lock()
            .unwrap()
            .terminal
            .clone()
            .unwrap_or(DirectWindowInputPublication::Pending)
    }
}

impl std::fmt::Debug for DirectWindowEvents {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectWindowEvents")
            .field("outputs", &self.events.len())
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
    ) -> Result<DirectWindowInputReceipt, Vec<WindowEvent>> {
        if events.is_empty() {
            return Err(events);
        }
        let Some(native_window) = WINIT_WINDOWS.with_borrow(|windows| {
            windows
                .get_window(window)
                .map(|actual| u64::from(actual.id()))
        }) else {
            return Err(events);
        };
        let publication = DirectPublication::new(events.len());
        let event = WinitUserEvent::DirectWindowInput {
            window,
            native_window,
            events: DirectWindowEvents {
                events,
                publication: publication.clone(),
            },
        };
        match self.0.queue_ordered_event(event) {
            Ok(delivery) => Ok(DirectWindowInputReceipt {
                delivery,
                publication,
            }),
            Err(winit::event_loop::EventLoopClosed(WinitUserEvent::DirectWindowInput {
                events,
                ..
            })) => Err(events.events),
            Err(_) => unreachable!("original direct input variant"),
        }
    }
}

/// Update the original native window's IME binding at an actual runner/Host
/// boundary. Unlike deferred Window component changes, withdrawal followed by
/// acquisition in the same frame reaches the platform twice. The cloned
/// wrapper retains the real window while no map or component borrow is held.
///
/// Returns false only when the original window is no longer available.
/// Call on the original main-thread event-loop owner.
pub fn set_window_ime(
    world: &mut World,
    window: Entity,
    projection: Option<(MacOSImeContext, [f64; 4])>,
) -> bool {
    if world.get::<Window>(window).is_none() {
        return false;
    }
    let Some(native) = WINIT_WINDOWS.with_borrow(|windows| windows.get_window(window).cloned())
    else {
        return false;
    };
    // Only actual native windows carry this original cache. Do not replace
    // its unrelated fields (resize, focus, mode and other pending changes).
    assert!(world.get::<crate::system::CachedWindow>(window).is_some());
    native.set_ime_context(projection.map(|(context, _)| context));
    if let Some((_, [left, top, right, bottom])) = projection {
        native.set_ime_cursor_area(
            LogicalPosition::new(left, top),
            LogicalSize::new(right - left, bottom - top),
        );
    }
    let mut actual = world.get_mut::<Window>(window).expect("original window");
    actual.ime_enabled = projection.is_some();
    if let Some((_, [left, top, ..])) = projection {
        actual.ime_position.x = left as f32;
        actual.ime_position.y = top as f32;
    }
    let enabled = actual.ime_enabled;
    let position = actual.ime_position;
    let mut cache = world
        .get_mut::<crate::system::CachedWindow>(window)
        .expect("original window cache");
    cache.ime_enabled = enabled;
    cache.ime_position = position;
    true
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

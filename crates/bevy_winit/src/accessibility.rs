//! Helpers for mapping window entities to accessibility types

use alloc::sync::Arc;
use bevy_input_focus::InputFocus;
use core::cell::RefCell;
use std::sync::Mutex;
use winit::event_loop::ActiveEventLoop;

pub use accesskit::NodeId;
use accesskit::{
    ActionHandler, ActionRequest, ActivationHandler, DeactivationHandler, Node, Role, TreeId,
    TreeInfo, TreeUpdate,
};
use accesskit_winit::Adapter;
use bevy_a11y::{
    AccessibilityNode, AccessibilityRequested, AccessibilitySystems,
    ActionRequest as ActionRequestWrapper, ManageAccessibilityUpdates,
};
use bevy_app::{App, Plugin, PostUpdate};
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::{entity::EntityHashMap, prelude::*, system::NonSendMarker};
use bevy_window::{PrimaryWindow, Window, WindowClosed};

thread_local! {
    /// Temporary storage of access kit adapter data to replace usage of `!Send` resources. This will be replaced with proper
    /// storage of `!Send` data after issue #17667 is complete.
    pub static ACCESS_KIT_ADAPTERS: RefCell<AccessKitAdapters> = const { RefCell::new(AccessKitAdapters::new()) };
}

/// Maps window entities to their `AccessKit` [`Adapter`]s.
#[derive(Default, Deref, DerefMut)]
pub struct AccessKitAdapters(pub EntityHashMap<Adapter>);

impl AccessKitAdapters {
    /// Creates a new empty `AccessKitAdapters`.
    pub const fn new() -> Self {
        Self(EntityHashMap::new())
    }
}

mod mapping;
mod source;
pub use source::{
    AccessibilityCurrent, AccessibilityExportObservation, AccessibilityExportRetirement,
    AccessibilitySourceError, AccessibilitySourceLimits, AccessibilitySourceObservation,
    AccessibilitySourceRetirement, OriginalAccessibilityAction, OriginalAccessibilityEvent,
    OriginalAccessibilityExport, OriginalAccessibilityLease, OriginalAccessibilityProof,
    OriginalAccessibilityReadOnly, OriginalAccessibilitySource, WinitActionRequestHandler,
};

/// Maps window entities to their respective original accessibility handlers.
#[derive(Resource, Default, Deref, DerefMut)]
pub struct WinitActionRequestHandlers(pub EntityHashMap<Arc<Mutex<WinitActionRequestHandler>>>);

impl WinitActionRequestHandlers {
    /// Borrow the same source created with this window's original SDK adapter.
    /// This lookup grants no export/currentness proof and creates no new birth.
    pub fn original_source(&self, window: Entity) -> Option<OriginalAccessibilitySource> {
        self.get(&window).map(WinitActionRequestHandler::source)
    }
}

struct AccessKitState {
    name: String,
    root: NodeId,
    requested: AccessibilityRequested,
}

impl AccessKitState {
    fn new(
        name: impl Into<String>,
        root: NodeId,
        requested: AccessibilityRequested,
    ) -> Arc<Mutex<Self>> {
        let name = name.into();

        Arc::new(Mutex::new(Self {
            name,
            root,
            requested,
        }))
    }

    fn build_root(&mut self) -> Node {
        let mut node = Node::new(Role::Window);
        node.set_label(self.name.clone());
        node
    }

    fn build_initial_tree(&mut self) -> TreeUpdate {
        let root = self.build_root();
        let accesskit_window_id = self.root;
        let mut tree = TreeInfo::new(accesskit_window_id);
        tree.toolkit_name = Some("Bevy".into());
        tree.toolkit_version = Some(env!("CARGO_PKG_VERSION").into());
        self.requested.set(true);

        TreeUpdate {
            nodes: vec![(accesskit_window_id, root)],
            tree: Some(tree),
            tree_id: TreeId::ROOT,
            focus: accesskit_window_id,
        }
    }
}

struct WinitActivationHandler(Arc<Mutex<AccessKitState>>);

impl ActivationHandler for WinitActivationHandler {
    fn request_initial_tree(&mut self) -> Option<TreeUpdate> {
        Some(self.0.lock().unwrap().build_initial_tree())
    }
}

impl WinitActivationHandler {
    pub fn new(state: Arc<Mutex<AccessKitState>>) -> Self {
        Self(state)
    }
}

#[derive(Clone)]
struct WinitActionHandler(OriginalAccessibilitySource);

impl ActionHandler for WinitActionHandler {
    fn do_action(&mut self, request: ActionRequest) {
        self.0.enqueue(request);
    }
}

impl WinitActionHandler {
    pub fn new(handler: Arc<Mutex<WinitActionRequestHandler>>) -> Self {
        Self(WinitActionRequestHandler::source(&handler))
    }
}

struct WinitDeactivationHandler(Arc<Mutex<WinitActionRequestHandler>>);

impl DeactivationHandler for WinitDeactivationHandler {
    fn deactivate_accessibility(&mut self) {
        if let Ok(mut source) = self.0.lock() {
            source.deactivate();
        }
    }
}

/// Prepares accessibility for a winit window.
pub(crate) fn prepare_accessibility_for_window(
    event_loop: &ActiveEventLoop,
    winit_window: &winit::window::Window,
    entity: Entity,
    name: String,
    accessibility_requested: AccessibilityRequested,
    adapters: &mut AccessKitAdapters,
    handlers: &mut WinitActionRequestHandlers,
) {
    // Birth and wire ROOT precede the SDK constructor: activation can call back
    // synchronously from that constructor and must use the same later root.
    let Ok(action_request_handler) = WinitActionRequestHandler::new(winit_window, entity) else {
        return;
    };
    let root = action_request_handler.lock().unwrap().root();
    let state = AccessKitState::new(name, root, accessibility_requested);
    let activation_handler = WinitActivationHandler::new(Arc::clone(&state));
    let action_handler = WinitActionHandler::new(Arc::clone(&action_request_handler));
    let deactivation_handler = WinitDeactivationHandler(Arc::clone(&action_request_handler));

    let adapter = Adapter::with_direct_handlers(
        event_loop,
        winit_window,
        activation_handler,
        action_handler,
        deactivation_handler,
    );

    adapters.insert(entity, adapter);
    handlers.insert(entity, action_request_handler);
}

fn window_closed(
    mut handlers: ResMut<WinitActionRequestHandlers>,
    mut window_closed_reader: MessageReader<WindowClosed>,
    _non_send_marker: NonSendMarker,
) {
    ACCESS_KIT_ADAPTERS.with_borrow_mut(|adapters| {
        for WindowClosed { window, .. } in window_closed_reader.read() {
            if let Some(handler) = handlers.remove(window) {
                handler.lock().unwrap().revoke_native();
            }
            // Adapter removal is not a missing export-withdrawal receipt.
            adapters.remove(window);
        }
    });
}

fn poll_receivers(
    handlers: Res<WinitActionRequestHandlers>,
    mut actions: MessageWriter<ActionRequestWrapper>,
) {
    for (_id, handler) in handlers.iter() {
        let mut handler = handler.lock().unwrap();
        // Managed means zero pops/copies by the stock consumer. Its exact
        // original queue is now drained solely by OriginalAccessibilitySource.
        if handler.managed() {
            continue;
        }
        while let Some(event) = handler.queue.pop_front() {
            if let source::QueuedAction::Stock(event) = event {
                actions.write(ActionRequestWrapper(event));
            }
        }
    }
}

fn should_update_accessibility_nodes(
    accessibility_requested: Res<AccessibilityRequested>,
    manage_accessibility_updates: Res<ManageAccessibilityUpdates>,
) -> bool {
    accessibility_requested.get() && manage_accessibility_updates.get()
}

fn update_accessibility_nodes(
    handlers: Res<WinitActionRequestHandlers>,
    focus: Option<Res<InputFocus>>,
    primary_window: Query<(Entity, &Window), With<PrimaryWindow>>,
    nodes: Query<(
        Entity,
        &AccessibilityNode,
        Option<&Children>,
        Option<&ChildOf>,
    )>,
    node_entities: Query<Entity, With<AccessibilityNode>>,
    _non_send_marker: NonSendMarker,
) {
    ACCESS_KIT_ADAPTERS.with_borrow_mut(|adapters| {
        let Ok((primary_window_id, primary_window)) = primary_window.single() else {
            return;
        };
        let Some(adapter) = adapters.get_mut(&primary_window_id) else {
            return;
        };
        let Some(focus) = focus else {
            return;
        };
        let Some(handler) = handlers.get(&primary_window_id) else {
            return;
        };
        let raw = update_adapter(
            nodes,
            node_entities,
            primary_window,
            primary_window_id,
            focus,
        );
        let prepared = {
            let Ok(mut source) = handler.try_lock() else {
                return;
            };
            source.prepare_export(raw)
        };
        let Ok((update, transaction)) = prepared else {
            return;
        };
        // The SDK may synchronously invoke its action/deactivation handlers.
        // No original producer/queue mutex may survive this actual SDK call.
        let mut invoked = false;
        adapter.update_if_active(|| {
            invoked = true;
            update
        });
        // Only closure invocation AND normal SDK return confirm submission.
        handler.lock().unwrap().commit_export(transaction, invoked);
    });
}

fn update_adapter(
    nodes: Query<(
        Entity,
        &AccessibilityNode,
        Option<&Children>,
        Option<&ChildOf>,
    )>,
    node_entities: Query<Entity, With<AccessibilityNode>>,
    primary_window: &Window,
    primary_window_id: Entity,
    focus: Res<InputFocus>,
) -> TreeUpdate {
    let mut to_update = vec![];
    let mut window_children = vec![];
    for (entity, node, children, child_of) in &nodes {
        let mut node = (**node).clone();
        queue_node_for_update(entity, child_of, &node_entities, &mut window_children);
        add_children_nodes(children, &node_entities, &mut node);
        let node_id = NodeId(entity.to_bits());
        to_update.push((node_id, node));
    }
    let mut window_node = Node::new(Role::Window);
    if primary_window.focused {
        let title = primary_window.title.clone();
        window_node.set_label(title.into_boxed_str());
    }
    window_node.set_children(window_children);
    let node_id = NodeId(primary_window_id.to_bits());
    let window_update = (node_id, window_node);
    to_update.insert(0, window_update);
    TreeUpdate {
        nodes: to_update,
        tree: None,
        tree_id: TreeId::ROOT,
        focus: NodeId(
            focus
                .get()
                .filter(|entity| node_entities.contains(*entity))
                .unwrap_or(primary_window_id)
                .to_bits(),
        ),
    }
}

#[inline]
fn queue_node_for_update(
    node_entity: Entity,
    child_of: Option<&ChildOf>,
    node_entities: &Query<Entity, With<AccessibilityNode>>,
    window_children: &mut Vec<NodeId>,
) {
    let should_push = if let Some(child_of) = child_of {
        !node_entities.contains(child_of.parent())
    } else {
        true
    };
    if should_push {
        window_children.push(NodeId(node_entity.to_bits()));
    }
}

#[inline]
fn add_children_nodes(
    children: Option<&Children>,
    node_entities: &Query<Entity, With<AccessibilityNode>>,
    node: &mut Node,
) {
    let Some(children) = children else {
        return;
    };
    for child in children {
        let id = NodeId(child.to_bits());
        if node_entities.contains(*child) && !node.children().contains(&id) {
            node.push_child(id);
        }
    }
}

/// Implements winit-specific `AccessKit` functionality.
pub struct AccessKitPlugin;

impl Plugin for AccessKitPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<WinitActionRequestHandlers>()
            .add_message::<ActionRequestWrapper>()
            .add_systems(
                PostUpdate,
                (
                    poll_receivers,
                    update_accessibility_nodes
                        .run_if(should_update_accessibility_nodes)
                        // This is unlikely to result in real conflicts,
                        // as FocusChangeEvents only mutates internal state of InputFocus,
                        // and update_accessibility_nodes only reads from it.
                        // However, in case this changes in the future, this is a safer choice,
                        // as accessibility updates could conceivably want to read focus change events.
                        .after(bevy_input_focus::InputFocusSystems::FocusChangeEvents),
                    window_closed
                        .before(poll_receivers)
                        .before(update_accessibility_nodes),
                )
                    .in_set(AccessibilitySystems::Update),
            );
    }
}

#[cfg(test)]
mod explicit_children_tests {
    use super::*;
    use bevy_ecs::system::RunSystemOnce;

    #[test]
    fn export_preserves_explicit_children_and_adds_unlisted_ecs_children_once() {
        let mut world = World::new();
        let window = world.spawn_empty().id();
        let root = world
            .spawn(AccessibilityNode(Node::new(Role::TextInput)))
            .id();
        let first = world
            .spawn(AccessibilityNode(Node::new(Role::TextRun)))
            .id();
        let second = world
            .spawn(AccessibilityNode(Node::new(Role::TextRun)))
            .id();
        let third = world.spawn(AccessibilityNode(Node::new(Role::Label))).id();
        let non_ax = world.spawn_empty().id();
        for child in [first, second, third, non_ax] {
            world.entity_mut(child).insert(ChildOf(root));
        }
        // Explicit AX order differs from ECS order. The explicit references
        // must survive, and the unlisted ECS child must appear exactly once.
        let explicit = [NodeId(second.to_bits()), NodeId(first.to_bits())];
        world
            .get_mut::<AccessibilityNode>(root)
            .unwrap()
            .set_children(explicit);
        world.insert_resource(InputFocus::default());
        let update = world
            .run_system_once(
                move |nodes: Query<(
                    Entity,
                    &AccessibilityNode,
                    Option<&Children>,
                    Option<&ChildOf>,
                )>,
                      entities: Query<Entity, With<AccessibilityNode>>,
                      focus: Res<InputFocus>| {
                    update_adapter(nodes, entities, &Window::default(), window, focus)
                },
            )
            .unwrap();
        let (_, exported) = update
            .nodes
            .iter()
            .find(|(id, _)| *id == NodeId(root.to_bits()))
            .unwrap();
        assert_eq!(
            exported.children(),
            [explicit[0], explicit[1], NodeId(third.to_bits())]
        );
        assert_eq!(
            world.get::<AccessibilityNode>(root).unwrap().children(),
            explicit
        );
    }
}

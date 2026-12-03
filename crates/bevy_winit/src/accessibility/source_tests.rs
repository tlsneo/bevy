//! Controlled original-producer transactions. These are NOT physical SDK evidence.
use super::*;
use accesskit::{Node, Role, TextPosition, TextSelection};
use bevy_ecs::{message::Messages, prelude::World, system::RunSystemOnce};

struct Case {
    source: OriginalAccessibilitySource,
    lease: OriginalAccessibilityLease,
    window: Entity,
    control: NodeId,
    child: NodeId,
}
impl Case {
    fn new() -> Self {
        let mut world = World::new();
        let window = world.spawn_empty().id();
        let control = NodeId(world.spawn_empty().id().to_bits());
        let child = NodeId(world.spawn_empty().id().to_bits());
        let handler =
            WinitActionRequestHandler::new_for_native_id(WindowId::dummy(), window).unwrap();
        let source = WinitActionRequestHandler::source(&handler);
        let lease = source
            .bind_native_id(
                WindowId::dummy(),
                AccessibilitySourceLimits {
                    max_source_bytes: 2 * 1024 * 1024,
                    max_queued_events: 2,
                    max_event_bytes: 1024 * 1024,
                },
            )
            .unwrap();
        Self {
            source,
            lease,
            window,
            control,
            child,
        }
    }
    fn export(&self, id: NodeId, root: NodeId) -> OriginalAccessibilityExport {
        self.source
            .reserve_export(
                &self.lease,
                vec![id],
                vec![Action::Click],
                Arc::new(1usize),
                size_of::<usize>(),
                root,
            )
            .unwrap()
    }
    fn raw_tree(&self, child: bool) -> TreeUpdate {
        let mut window = Node::new(Role::Window);
        window.set_children([self.control]);
        let mut control = Node::new(Role::Button);
        if child {
            control.set_children([self.child]);
        }
        let mut nodes = vec![
            (NodeId(self.window.to_bits()), window),
            (self.control, control),
        ];
        if child {
            nodes.push((self.child, Node::new(Role::ListBoxOption)));
        }
        TreeUpdate {
            nodes,
            tree: None,
            tree_id: TreeId::ROOT,
            focus: self.control,
        }
    }
    fn submit(&self, child: bool, invoked: bool) -> TreeUpdate {
        let (update, transaction) = self
            .source
            .state
            .lock()
            .unwrap()
            .prepare_export(self.raw_tree(child))
            .unwrap();
        // The real caller performs Adapter::update_if_active between these calls.
        // This controlled transaction tests receipts; it does not pretend to call that SDK.
        self.source
            .state
            .lock()
            .unwrap()
            .commit_export(transaction, invoked);
        update
    }
    fn proof(&self, export: &OriginalAccessibilityExport) -> OriginalAccessibilityProof {
        match self.source.observe_export(export) {
            AccessibilityExportObservation::Exported(proof) => proof,
            other => panic!("expected submitted controlled revision, got {other:?}"),
        }
    }
    fn click(&self, node: NodeId) {
        self.source.enqueue(ActionRequest {
            action: Action::Click,
            target_tree: TreeId::ROOT,
            target_node: node,
            data: None,
        });
    }
    fn pop(&self) -> OriginalAccessibilityEvent {
        self.source
            .poll_native_id(&self.lease, WindowId::dummy())
            .unwrap()
            .expect("one original callback")
    }
}

#[test]
fn initial_activation_and_later_update_use_the_creation_time_root_before_and_after_bind() {
    let mut world = World::new();
    let window = world.spawn_empty().id();
    let control = NodeId(world.spawn_empty().id().to_bits());
    let child = NodeId(world.spawn_empty().id().to_bits());
    let handler = WinitActionRequestHandler::new_for_native_id(WindowId::dummy(), window).unwrap();
    let source = WinitActionRequestHandler::source(&handler);
    let root = handler.lock().unwrap().root();
    let state = crate::accessibility::AccessKitState::new(
        "controlled",
        root,
        bevy_a11y::AccessibilityRequested::default(),
    );
    let initial = state.lock().unwrap().build_initial_tree();
    assert_eq!(initial.tree.unwrap().root, root);
    assert_eq!(initial.nodes[0].0, root);
    assert_eq!(initial.focus, root);
    let lease = source
        .bind_native_id(
            WindowId::dummy(),
            AccessibilitySourceLimits {
                max_source_bytes: 2 * 1024 * 1024,
                max_queued_events: 2,
                max_event_bytes: 1024 * 1024,
            },
        )
        .unwrap();
    let case = Case {
        source,
        lease,
        window,
        control,
        child,
    };
    assert_eq!(state.lock().unwrap().build_initial_tree().focus, root);
    let export = case.export(case.control, case.control);
    let update = case.submit(false, true);
    assert!(update.tree.is_none());
    assert_eq!(update.nodes[0].0, root);
    let proof = case.proof(&export);
    assert_eq!(update.focus, proof.node(case.control).unwrap());
    assert!(update.nodes[1].1.supports_action(Action::Click));
}

#[test]
fn managed_takeover_rejects_preexisting_stock_requests_without_retroactive_provenance() {
    let mut case = Case::new();
    assert!(
        case.source
            .retire(&case.lease)
            .unwrap()
            .association_released
    );
    case.submit(false, true);
    let wire = case
        .source
        .state
        .lock()
        .unwrap()
        .mapping
        .iter()
        .find(|entry| entry.internal == case.control)
        .unwrap()
        .wire;
    case.click(wire);
    assert!(matches!(case.source.state.lock().unwrap().queue.front(),
        Some(QueuedAction::Stock(request)) if request.target_node == case.control));
    case.lease = case
        .source
        .bind_native_id(
            WindowId::dummy(),
            AccessibilitySourceLimits {
                max_source_bytes: 2 * 1024 * 1024,
                max_queued_events: 2,
                max_event_bytes: 1024 * 1024,
            },
        )
        .unwrap();
    let state = case.source.state.lock().unwrap();
    assert!(state.queue.is_empty());
    assert_eq!(
        state.next_sequence, 0,
        "stock requests acquire no managed callback sequence"
    );
}

#[test]
fn inactive_is_not_exported_and_unchanged_updates_keep_the_same_committed_revision() {
    let case = Case::new();
    let export = case.export(case.control, case.control);
    case.submit(false, false);
    assert!(matches!(
        case.source.observe_export(&export),
        AccessibilityExportObservation::Inactive
    ));
    case.submit(false, true);
    let first = case.proof(&export);
    case.submit(false, true);
    let second = case.proof(&export);
    assert!(first.is_current());
    assert_eq!(first.revision(), second.revision());
    assert_eq!(first.node(case.control), second.node(case.control));
    case.source
        .update_export(
            &case.lease,
            &export,
            vec![case.control],
            vec![Action::Click],
            Arc::new(2usize),
            size_of::<usize>(),
        )
        .unwrap();
    assert!(!first.is_current());
    case.submit(false, true);
    let next = case.proof(&export);
    assert_eq!(first.node(case.control), next.node(case.control));
    assert_ne!(first.revision(), next.revision());
}

#[test]
fn one_managed_queue_retains_event_charge_after_pop_and_returns_authority_then_event() {
    let case = Case::new();
    let export = case.export(case.control, case.control);
    case.submit(false, true);
    case.click(case.proof(&export).node(case.control).unwrap());
    let bytes = case.source.state.lock().unwrap().event_bytes;
    assert!(bytes > 0);
    let mut world = World::new();
    let mut handlers = crate::accessibility::WinitActionRequestHandlers::default();
    handlers.insert(case.window, Arc::clone(&case.source.state));
    world.insert_resource(handlers);
    world.init_resource::<Messages<bevy_a11y::ActionRequest>>();
    world
        .run_system_once(crate::accessibility::poll_receivers)
        .unwrap();
    assert!(world
        .resource::<Messages<bevy_a11y::ActionRequest>>()
        .is_empty());
    assert_eq!(case.source.state.lock().unwrap().queue.len(), 1);
    let event = case.pop();
    assert_eq!(case.source.state.lock().unwrap().event_bytes, bytes);
    let action = case.source.claim_action(&case.lease, &event).unwrap();
    assert!(matches!(
        case.source.claim_action(&case.lease, &event),
        Err(AccessibilitySourceError::Stale)
    ));
    assert!(case.source.return_event(&case.lease, &event).is_err());
    action
        .with_current(
            |_| false,
            || {
                // The actual effect enters with no source/queue mutex held.
                assert!(case.source.state.try_lock().is_ok());
            },
        )
        .unwrap();
    case.source.return_action(&case.lease, &event).unwrap();
    assert!(matches!(
        action.with_current(|_| true, || ()),
        Err(AccessibilitySourceError::Closed)
    ));
    case.source.return_event(&case.lease, &event).unwrap();
    assert_eq!(case.source.state.lock().unwrap().event_bytes, 0);
    assert!(case.source.return_event(&case.lease, &event).is_err());
}

#[test]
fn unknown_action_and_explicit_queue_or_event_capacity_reject_at_ingress() {
    let case = Case::new();
    let export = case.export(case.control, case.control);
    case.submit(false, true);
    let wire = case.proof(&export).node(case.control).unwrap();
    case.source.enqueue(ActionRequest {
        action: Action::Decrement,
        target_tree: TreeId::ROOT,
        target_node: wire,
        data: None,
    });
    assert!(case.source.state.lock().unwrap().queue.is_empty());
    case.click(wire);
    case.click(wire);
    case.click(wire);
    assert_eq!(case.source.state.lock().unwrap().queue.len(), 2);
    for _ in 0..2 {
        let event = case.pop();
        case.source.return_event(&case.lease, &event).unwrap();
    }
    case.source
        .state
        .lock()
        .unwrap()
        .association
        .as_mut()
        .unwrap()
        .limits
        .max_event_bytes = 1;
    case.click(wire);
    assert!(case.source.state.lock().unwrap().queue.is_empty());
    assert_eq!(case.source.state.lock().unwrap().event_bytes, 0);
    assert_eq!(case.source.birth.callbacks.load(Ordering::Acquire), 0);
}

#[test]
fn frozen_wire_selection_is_translated_back_without_clamping_or_replacing_the_request() {
    let case = Case::new();
    let export = case
        .source
        .reserve_export(
            &case.lease,
            vec![case.control, case.child],
            vec![Action::SetTextSelection],
            Arc::new(1usize),
            size_of::<usize>(),
            case.control,
        )
        .unwrap();
    case.submit(true, true);
    let proof = case.proof(&export);
    let wire_root = proof.node(case.control).unwrap();
    let wire_run = proof.node(case.child).unwrap();
    let request = ActionRequest {
        action: Action::SetTextSelection,
        target_tree: TreeId::ROOT,
        target_node: wire_root,
        data: Some(ActionData::SetTextSelection(TextSelection {
            anchor: TextPosition {
                node: wire_run,
                character_index: 2,
            },
            focus: TextPosition {
                node: wire_run,
                character_index: 9,
            },
        })),
    };
    case.source.enqueue(request.clone());
    let event = case.pop();
    assert_eq!(event.request(), &request);
    assert_eq!(event.internal_request().target_node, case.control);
    let Some(ActionData::SetTextSelection(selection)) = &event.internal_request().data else {
        panic!("original selection")
    };
    assert_eq!(
        (selection.anchor.node, selection.anchor.character_index),
        (case.child, 2)
    );
    assert_eq!(
        (selection.focus.node, selection.focus.character_index),
        (case.child, 9)
    );
    case.source.return_event(&case.lease, &event).unwrap();
    let mut invalid = request;
    let Some(ActionData::SetTextSelection(selection)) = &mut invalid.data else {
        unreachable!()
    };
    selection.anchor.node = NodeId(u64::MAX);
    case.source.enqueue(invalid);
    assert!(case.source.state.lock().unwrap().queue.is_empty());
}

#[test]
fn changed_input_never_resigns_a_held_callback_to_the_current_payload() {
    let case = Case::new();
    let export = case.export(case.control, case.control);
    case.submit(false, true);
    let old_wire = case.proof(&export).node(case.control).unwrap();
    case.click(old_wire);
    let event = case.pop();
    let action = case.source.claim_action(&case.lease, &event).unwrap();
    case.source
        .update_export(
            &case.lease,
            &export,
            vec![case.control],
            vec![Action::Click],
            Arc::new(2usize),
            size_of::<usize>(),
        )
        .unwrap();
    case.submit(false, true);
    let mut entered = false;
    let rejected = action.with_current(
        |facts| {
            assert_eq!(facts.captured.downcast_ref::<usize>(), Some(&1));
            assert_eq!(facts.current.downcast_ref::<usize>(), Some(&2));
            assert!(case.source.state.try_lock().is_ok());
            false
        },
        || {
            entered = true;
        },
    );
    assert_eq!(rejected, Err(AccessibilitySourceError::Stale));
    assert!(!entered);
    assert_eq!(event.payload().downcast_ref::<usize>(), Some(&1));
    case.source.return_action(&case.lease, &event).unwrap();
    case.source.return_event(&case.lease, &event).unwrap();
}

#[test]
fn own_presentation_withdrawal_keeps_adopted_group_only_while_its_original_root_lives() {
    let case = Case::new();
    let root = case.export(case.control, case.control);
    let child = case.export(case.child, case.control);
    case.submit(true, true);
    let wire = case.proof(&child).node(case.child).unwrap();
    case.click(wire);
    let event = case.pop();
    let action = case.source.claim_action(&case.lease, &event).unwrap();
    let closing = case.source.retire_export(&child, true).unwrap();
    assert!(!closing.actions_returned && !closing.export_withdrawn);
    let withdrawn = case.submit(true, true);
    assert!(!withdrawn.nodes.iter().any(|(id, _)| *id == wire));
    case.click(wire);
    assert!(case.source.state.lock().unwrap().queue.is_empty());
    action
        .with_current(
            |facts| facts.presentation_withdrawn,
            || {
                let root_facts = case.source.retire_export(&root, false).unwrap();
                assert!(
                    !root_facts.actions_returned,
                    "logical root shares the actual synchronous effect borrower"
                );
            },
        )
        .unwrap();
    assert_eq!(
        action.with_current(|_| true, || ()),
        Err(AccessibilitySourceError::Closed)
    );
    case.source.return_action(&case.lease, &event).unwrap();
    case.source.return_event(&case.lease, &event).unwrap();
    case.submit(true, true);
    assert!(
        case.source
            .retire_export(&child, true)
            .unwrap()
            .export_withdrawn
    );
    assert!(
        case.source
            .retire_export(&root, false)
            .unwrap()
            .export_withdrawn
    );
    assert!(
        case.source
            .retire(&case.lease)
            .unwrap()
            .association_released
    );
    assert!(
        case.source
            .retire(&case.lease)
            .unwrap()
            .association_released,
        "actual receipt remains idempotent while App input close is pending"
    );
}

#[test]
fn window_disappearance_cannot_manufacture_an_unobserved_export_withdrawal() {
    let case = Case::new();
    let export = case.export(case.control, case.control);
    case.submit(false, true);
    case.source.state.lock().unwrap().revoke_native();
    let facts = case.source.retire_export(&export, false).unwrap();
    assert!(facts.admission_revoked && facts.actions_returned && facts.callbacks_returned);
    assert!(!facts.export_withdrawn);
    assert!(
        !case
            .source
            .retire(&case.lease)
            .unwrap()
            .association_released
    );
    assert_eq!(
        case.source.state.lock().unwrap().records.len(),
        1,
        "unknown actual receipt retains original custody"
    );
}

#[test]
fn never_submitted_reservation_returns_without_faking_an_sdk_withdrawal() {
    let case = Case::new();
    let export = case.export(case.control, case.control);
    let facts = case.source.retire_export(&export, false).unwrap();
    assert!(
        facts.admission_revoked
            && facts.actions_returned
            && facts.callbacks_returned
            && facts.export_withdrawn
    );
    assert!(
        case.source
            .retire(&case.lease)
            .unwrap()
            .association_released
    );
}

#[test]
fn replacement_never_reuses_old_wire_ids_and_original_callback_return_is_independent() {
    let case = Case::new();
    let old = case.export(case.control, case.control);
    case.submit(false, true);
    let old_wire = case.proof(&old).node(case.control).unwrap();
    case.source.retire_export(&old, false).unwrap();
    case.submit(false, true);
    case.source.birth.callbacks.fetch_add(1, Ordering::AcqRel);
    let facts = case.source.retire_export(&old, false).unwrap();
    assert!(facts.export_withdrawn && !facts.callbacks_returned);
    assert_eq!(case.source.state.lock().unwrap().records.len(), 1);
    case.source.birth.callbacks.fetch_sub(1, Ordering::AcqRel);
    assert!(
        case.source
            .retire_export(&old, false)
            .unwrap()
            .callbacks_returned
    );
    let next = case.export(case.control, case.control);
    case.submit(false, true);
    let new_wire = case.proof(&next).node(case.control).unwrap();
    assert_ne!(old_wire, new_wire);
    case.click(old_wire);
    assert!(case.source.state.lock().unwrap().queue.is_empty());
    case.click(new_wire);
    assert_eq!(case.source.state.lock().unwrap().queue.len(), 1);
    assert_eq!(
        case.source.state.lock().unwrap().records.len(),
        1,
        "retired records do not accumulate as tombstones"
    );
}

#[test]
fn update_refuses_incoming_vector_capacity_before_changing_the_original_export() {
    let case = Case::new();
    let export = case.export(case.control, case.control);
    case.submit(false, true);
    let proof = case.proof(&export);
    let before = case.source.owned_bytes().unwrap();
    case.source
        .state
        .lock()
        .unwrap()
        .association
        .as_mut()
        .unwrap()
        .limits
        .max_source_bytes = before + 128;
    let mut nodes = Vec::with_capacity(512);
    nodes.push(case.control);
    let mut actions = Vec::with_capacity(512);
    actions.push(Action::Click);
    assert_eq!(
        case.source.update_export(
            &case.lease,
            &export,
            nodes,
            actions,
            Arc::new(2usize),
            size_of::<usize>()
        ),
        Err(AccessibilitySourceError::Capacity),
    );
    assert_eq!(case.source.owned_bytes(), Some(before));
    assert!(proof.is_current());
}

#[test]
fn pending_revision_keeps_the_old_committed_payload_in_source_charge() {
    let case = Case::new();
    let old_bytes = 64 * 1024 + size_of::<Vec<u8>>();
    let export = case
        .source
        .reserve_export(
            &case.lease,
            vec![case.control],
            vec![Action::Click],
            Arc::new(vec![7u8; 64 * 1024]),
            old_bytes,
            case.control,
        )
        .unwrap();
    case.submit(false, true);
    let old = case.proof(&export);
    let next_bytes = 8 + size_of::<Vec<u8>>();
    case.source
        .update_export(
            &case.lease,
            &export,
            vec![case.control],
            vec![Action::Click],
            Arc::new(vec![8u8; 8]),
            next_bytes,
        )
        .unwrap();
    assert_eq!(
        old.payload().downcast_ref::<Vec<u8>>().unwrap().len(),
        64 * 1024
    );
    assert!(case.source.owned_bytes().unwrap() >= old_bytes + next_bytes);
    assert!(!old.is_current());
    case.submit(false, true);
    assert_eq!(
        case.proof(&export)
            .payload()
            .downcast_ref::<Vec<u8>>()
            .unwrap()
            .len(),
        8
    );
}

#[test]
fn first_actual_export_cannot_commit_past_the_explicit_source_byte_limit() {
    let case = Case::new();
    let export = case.export(case.control, case.control);
    let limit = case.source.owned_bytes().unwrap();
    case.source
        .state
        .lock()
        .unwrap()
        .association
        .as_mut()
        .unwrap()
        .limits
        .max_source_bytes = limit;
    let prepared = case
        .source
        .state
        .lock()
        .unwrap()
        .prepare_export(case.raw_tree(false));
    match prepared {
        Ok((_, transaction)) => {
            assert!(case.source.owned_bytes().unwrap() <= limit);
            case.source
                .state
                .lock()
                .unwrap()
                .commit_export(transaction, true);
            assert!(case.source.owned_bytes().unwrap() <= limit);
            assert!(case.proof(&export).is_current());
        }
        Err(AccessibilitySourceError::Capacity) => {
            assert!(case.source.owned_bytes().unwrap() <= limit);
            assert!(!matches!(
                case.source.observe_export(&export),
                AccessibilityExportObservation::Exported(_)
            ));
        }
        Err(error) => panic!("unexpected original producer refusal: {error:?}"),
    }
}

#[test]
fn held_callback_charges_its_frozen_payload_after_a_smaller_revision_replaces_it() {
    let case = Case::new();
    let old_bytes = 64 * 1024 + size_of::<Vec<u8>>();
    let export = case
        .source
        .reserve_export(
            &case.lease,
            vec![case.control],
            vec![Action::Click],
            Arc::new(vec![7u8; 64 * 1024]),
            old_bytes,
            case.control,
        )
        .unwrap();
    case.submit(false, true);
    let wire = case.proof(&export).node(case.control).unwrap();
    case.source
        .update_export(
            &case.lease,
            &export,
            vec![case.control],
            vec![Action::Click],
            Arc::new(vec![8u8; 8]),
            8 + size_of::<Vec<u8>>(),
        )
        .unwrap();
    // A callback still carries the actual previously submitted revision.
    case.click(wire);
    let event = case.pop();
    case.submit(false, true);
    assert_eq!(
        event.payload().downcast_ref::<Vec<u8>>().unwrap().len(),
        64 * 1024
    );
    assert!(event.capture.bytes >= old_bytes);
    let held = case.source.owned_bytes().unwrap();
    case.source.return_event(&case.lease, &event).unwrap();
    assert!(held - case.source.owned_bytes().unwrap() >= old_bytes);
}

#[test]
fn in_flight_export_is_charged_and_cannot_be_replaced_before_its_actual_return() {
    let case = Case::new();
    let export = case.export(case.control, case.control);
    let before = case.source.owned_bytes().unwrap();
    let (_, transaction) = case
        .source
        .state
        .lock()
        .unwrap()
        .prepare_export(case.raw_tree(false))
        .unwrap();
    assert!(case.source.owned_bytes().unwrap() > before);
    assert_eq!(
        case.source.update_export(
            &case.lease,
            &export,
            vec![case.control],
            vec![Action::Click],
            Arc::new(2usize),
            size_of::<usize>(),
        ),
        Err(AccessibilitySourceError::Busy)
    );
    let closing = case.source.retire_export(&export, false).unwrap();
    assert!(!closing.export_withdrawn);
    case.source
        .state
        .lock()
        .unwrap()
        .commit_export(transaction, true);
    let closing = case.source.retire_export(&export, false).unwrap();
    assert!(
        !closing.export_withdrawn,
        "a real first submission still owes native withdrawal"
    );
    assert!(case.source.state.lock().unwrap().records[0].ever_exported);
    assert_eq!(case.source.state.lock().unwrap().inflight_bytes, 0);
    case.submit(false, true);
    assert!(
        case.source
            .retire_export(&export, false)
            .unwrap()
            .export_withdrawn
    );
}

#[test]
fn native_close_during_first_submission_keeps_the_actual_export_receipt_unknown() {
    let case = Case::new();
    let export = case.export(case.control, case.control);
    let (_, transaction) = case
        .source
        .state
        .lock()
        .unwrap()
        .prepare_export(case.raw_tree(false))
        .unwrap();
    case.source.state.lock().unwrap().revoke_native();
    case.source
        .state
        .lock()
        .unwrap()
        .commit_export(transaction, true);
    let closing = case.source.retire_export(&export, false).unwrap();
    assert!(closing.admission_revoked && closing.actions_returned && closing.callbacks_returned);
    assert!(!closing.export_withdrawn);
    assert!(
        !case
            .source
            .retire(&case.lease)
            .unwrap()
            .association_released
    );
}

#[test]
fn updated_control_members_cannot_take_over_the_original_native_root() {
    let case = Case::new();
    let export = case.export(case.control, case.control);
    case.submit(false, true);
    let proof = case.proof(&export);
    assert_eq!(
        case.source.update_export(
            &case.lease,
            &export,
            vec![case.control, NodeId(case.window.to_bits())],
            vec![Action::Click],
            Arc::new(2usize),
            size_of::<usize>(),
        ),
        Err(AccessibilitySourceError::Stale)
    );
    assert!(proof.is_current());
    assert_eq!(
        case.source.state.lock().unwrap().mapping[0].wire,
        case.source.birth.root
    );
}

#[test]
fn first_pending_callback_keeps_original_custody_until_the_actual_submission_returns() {
    let case = Case::new();
    let export = case.export(case.control, case.control);
    let (tree, transaction) = case
        .source
        .state
        .lock()
        .unwrap()
        .prepare_export(case.raw_tree(false))
        .unwrap();
    let transaction_bytes = size_of::<ExportTransaction>()
        + transaction.records.capacity() * size_of::<(u64, u64, Option<Arc<ExportSnapshot>>)>();
    let wire = tree.focus;
    case.click(wire);
    case.click(wire);
    assert_eq!(case.source.observation().unwrap().queued_events, 2);
    assert!(matches!(
        case.source.observe_export(&export),
        AccessibilityExportObservation::Pending
    ));
    let event = case.pop();
    let original_sequence = event.sequence();
    let original_bytes = event.bytes();
    let calls = AtomicUsize::new(0);
    let qualifications = AtomicUsize::new(0);
    for _ in 0..3 {
        assert!(matches!(
            case.source.claim_action(&case.lease, &event),
            Err(AccessibilitySourceError::Busy)
        ));
        assert_eq!(
            event.currentness().with_current(
                |_| {
                    qualifications.fetch_add(1, Ordering::Relaxed);
                    true
                },
                || {
                    calls.fetch_add(1, Ordering::Relaxed);
                }
            ),
            Err(AccessibilitySourceError::Busy)
        );
        assert_eq!(event.capture.status.load(Ordering::Acquire), 1);
        let observed = case.source.observation().unwrap();
        assert_eq!(observed.held_events, 1);
        assert_eq!(observed.queued_events, 1);
        assert_eq!(observed.action_borrowers, 0);
        assert_eq!(observed.effect_borrowers, 0);
    }
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert_eq!(qualifications.load(Ordering::Relaxed), 0);
    let before_commit = case.source.owned_bytes().unwrap();
    case.source
        .state
        .lock()
        .unwrap()
        .commit_export(transaction, true);
    assert_eq!(
        before_commit - case.source.owned_bytes().unwrap(),
        transaction_bytes,
        "the same pending snapshot allocation moves to committed without double charging"
    );
    assert_eq!(event.sequence(), original_sequence);
    assert_eq!(event.bytes(), original_bytes);
    assert!(Arc::ptr_eq(
        &event.capture.snapshot,
        &case.proof(&export).snapshot
    ));
    let action = case.source.claim_action(&case.lease, &event).unwrap();
    action
        .with_current(
            |_| panic!("actual committed snapshot needs no continuation"),
            || {
                calls.fetch_add(1, Ordering::Relaxed);
            },
        )
        .unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    case.source.return_action(&case.lease, &event).unwrap();
    case.source.return_event(&case.lease, &event).unwrap();
    let next = case.pop();
    assert_ne!(next.sequence(), original_sequence);
    case.source.return_event(&case.lease, &next).unwrap();
    let observed = case.source.observation().unwrap();
    assert_eq!(
        (
            observed.queued_events,
            observed.held_events,
            observed.action_borrowers,
            observed.callback_inflight,
            observed.effect_borrowers
        ),
        (0, 0, 0, 0, 0)
    );
}

#[test]
fn changed_wire_inputs_capture_the_pending_target_and_root_without_resigning_old_callbacks() {
    let case = Case::new();
    let root = case.export(case.control, case.control);
    let child = case.export(case.child, case.control);
    case.submit(true, true);
    let wire = case.proof(&child).node(case.child).unwrap();
    case.click(wire);
    let old = case.pop();
    let old_action = case.source.claim_action(&case.lease, &old).unwrap();
    case.source
        .update_export(
            &case.lease,
            &root,
            vec![case.control],
            vec![Action::Click],
            Arc::new(3usize),
            size_of::<usize>(),
        )
        .unwrap();
    case.source
        .update_export(
            &case.lease,
            &child,
            vec![case.child],
            vec![Action::Click],
            Arc::new(2usize),
            size_of::<usize>(),
        )
        .unwrap();
    let (_, transaction) = case
        .source
        .state
        .lock()
        .unwrap()
        .prepare_export(case.raw_tree(true))
        .unwrap();
    case.click(wire);
    let pending = case.pop();
    assert_eq!(pending.payload().downcast_ref::<usize>(), Some(&2));
    assert_eq!(
        pending
            .capture
            .root_snapshot
            .payload
            .downcast_ref::<usize>(),
        Some(&3)
    );
    assert!(matches!(
        case.source.claim_action(&case.lease, &pending),
        Err(AccessibilitySourceError::Busy)
    ));
    assert_eq!(
        pending.currentness().with_current(|_| true, || ()),
        Err(AccessibilitySourceError::Busy)
    );
    case.source
        .state
        .lock()
        .unwrap()
        .commit_export(transaction, true);
    assert_eq!(old.payload().downcast_ref::<usize>(), Some(&1));
    assert_eq!(
        old_action.with_current(
            |facts| {
                assert_eq!(facts.captured.downcast_ref::<usize>(), Some(&1));
                assert_eq!(facts.current.downcast_ref::<usize>(), Some(&2));
                assert_eq!(facts.captured_root.downcast_ref::<usize>(), Some(&1));
                assert_eq!(facts.current_root.downcast_ref::<usize>(), Some(&3));
                false
            },
            || panic!("old callback must not become a newly signed action")
        ),
        Err(AccessibilitySourceError::Stale)
    );
    let action = case.source.claim_action(&case.lease, &pending).unwrap();
    action
        .with_current(
            |_| panic!("exact pending target and root became committed"),
            || (),
        )
        .unwrap();
    for event in [&old, &pending] {
        case.source.return_action(&case.lease, event).unwrap();
        case.source.return_event(&case.lease, event).unwrap();
    }
}

#[test]
fn pending_text_selection_uses_the_new_transactions_frozen_member_mapping() {
    let case = Case::new();
    let export = case
        .source
        .reserve_export(
            &case.lease,
            vec![case.control],
            vec![Action::SetTextSelection],
            Arc::new(1usize),
            size_of::<usize>(),
            case.control,
        )
        .unwrap();
    case.submit(false, true);
    let old = case.proof(&export);
    assert!(old.node(case.child).is_none());
    case.source
        .update_export(
            &case.lease,
            &export,
            vec![case.control, case.child],
            vec![Action::SetTextSelection],
            Arc::new(2usize),
            size_of::<usize>(),
        )
        .unwrap();
    let (tree, transaction) = case
        .source
        .state
        .lock()
        .unwrap()
        .prepare_export(case.raw_tree(true))
        .unwrap();
    let wire_child = tree
        .nodes
        .iter()
        .find(|(_, node)| node.role() == Role::ListBoxOption)
        .unwrap()
        .0;
    let request = ActionRequest {
        action: Action::SetTextSelection,
        target_tree: TreeId::ROOT,
        target_node: tree.focus,
        data: Some(ActionData::SetTextSelection(TextSelection {
            anchor: TextPosition {
                node: wire_child,
                character_index: 2,
            },
            focus: TextPosition {
                node: wire_child,
                character_index: 9,
            },
        })),
    };
    case.source.enqueue(request.clone());
    let event = case.pop();
    assert_eq!(event.request(), &request);
    let Some(ActionData::SetTextSelection(selection)) = &event.internal_request().data else {
        panic!("the original selection payload")
    };
    assert_eq!(
        (selection.anchor.node, selection.anchor.character_index),
        (case.child, 2)
    );
    assert_eq!(
        (selection.focus.node, selection.focus.character_index),
        (case.child, 9)
    );
    assert_eq!(
        event.currentness().with_current(|_| true, || ()),
        Err(AccessibilitySourceError::Busy)
    );
    case.source
        .state
        .lock()
        .unwrap()
        .commit_export(transaction, true);
    let action = case.source.claim_action(&case.lease, &event).unwrap();
    action.with_current(|_| false, || ()).unwrap();
    case.source.return_action(&case.lease, &event).unwrap();
    case.source.return_event(&case.lease, &event).unwrap();
}

#[test]
fn pending_callback_failure_and_native_close_keep_independent_return_obligations() {
    for native_close in [false, true] {
        let case = Case::new();
        let export = case.export(case.control, case.control);
        let (tree, transaction) = case
            .source
            .state
            .lock()
            .unwrap()
            .prepare_export(case.raw_tree(false))
            .unwrap();
        case.click(tree.focus);
        let event = case.pop();
        assert_eq!(
            event.currentness().with_current(|_| true, || ()),
            Err(AccessibilitySourceError::Busy)
        );
        if native_close {
            case.source.state.lock().unwrap().revoke_native();
        }
        case.source
            .state
            .lock()
            .unwrap()
            .commit_export(transaction, native_close);
        assert!(matches!(
            case.source.claim_action(&case.lease, &event),
            Err(AccessibilitySourceError::Closed | AccessibilitySourceError::Inactive)
        ));
        assert!(matches!(
            event
                .currentness()
                .with_current(|_| true, || panic!("no effect")),
            Err(AccessibilitySourceError::Closed | AccessibilitySourceError::Inactive)
        ));
        let before = case.source.retire_export(&export, false).unwrap();
        assert!(!before.actions_returned);
        assert!(before.callbacks_returned);
        assert_eq!(before.export_withdrawn, !native_close);
        assert_eq!(case.source.observation().unwrap().held_events, 1);
        case.source.return_event(&case.lease, &event).unwrap();
        let after = case.source.retire_export(&export, false).unwrap();
        assert!(after.actions_returned && after.callbacks_returned);
        assert_eq!(after.export_withdrawn, !native_close);
        assert_eq!(
            case.source
                .retire(&case.lease)
                .unwrap()
                .association_released,
            !native_close
        );
    }
}

#[test]
fn deactivation_reactivation_retires_the_original_record_before_rebinding_the_same_node() {
    let case = Case::new();
    let export = case.export(case.control, case.control);
    case.submit(false, true);
    let old_wire = case.proof(&export).node(case.control).unwrap();
    case.click(old_wire);
    let event = case.pop();
    let action = case.source.claim_action(&case.lease, &event).unwrap();
    case.source.state.lock().unwrap().deactivate();
    assert_eq!(
        action.with_current(|_| true, || ()),
        Err(AccessibilitySourceError::Closed)
    );
    let closing = case.source.retire_export(&export, false).unwrap();
    assert!(closing.admission_revoked && closing.callbacks_returned);
    assert!(!closing.actions_returned && !closing.export_withdrawn);
    let actual = case.submit(false, true);
    assert!(!actual.nodes.iter().any(|(id, _)| *id == old_wire));
    let withdrawn = case.source.retire_export(&export, false).unwrap();
    assert!(withdrawn.export_withdrawn && !withdrawn.actions_returned);
    assert!(matches!(
        case.source.reserve_export(
            &case.lease,
            vec![case.control],
            vec![Action::Click],
            Arc::new(1usize),
            size_of::<usize>(),
            case.control
        ),
        Err(AccessibilitySourceError::Stale)
    ));
    case.source.return_action(&case.lease, &event).unwrap();
    case.source.return_event(&case.lease, &event).unwrap();
    let returned = case.source.retire_export(&export, false).unwrap();
    assert!(
        returned.admission_revoked
            && returned.actions_returned
            && returned.callbacks_returned
            && returned.export_withdrawn
    );
    let next = case.export(case.control, case.control);
    case.submit(false, true);
    let next_wire = case.proof(&next).node(case.control).unwrap();
    assert_ne!(next_wire, old_wire);
    case.click(old_wire);
    assert_eq!(case.source.observation().unwrap().queued_events, 0);
    case.click(next_wire);
    let next_event = case.pop();
    assert_eq!(next_event.payload().downcast_ref::<usize>(), Some(&1));
    case.source.return_event(&case.lease, &next_event).unwrap();
}

#[test]
fn an_unsubmitted_pending_callback_never_acquires_the_later_retrys_receipt() {
    let case = Case::new();
    let export = case.export(case.control, case.control);
    let (tree, transaction) = case
        .source
        .state
        .lock()
        .unwrap()
        .prepare_export(case.raw_tree(false))
        .unwrap();
    case.click(tree.focus);
    let original = case.pop();
    case.source
        .state
        .lock()
        .unwrap()
        .commit_export(transaction, false);
    assert!(matches!(
        case.source.claim_action(&case.lease, &original),
        Err(AccessibilitySourceError::Inactive)
    ));
    case.submit(false, true);
    let proof = case.proof(&export);
    assert!(!Arc::ptr_eq(&original.capture.snapshot, &proof.snapshot));
    assert!(matches!(
        case.source.claim_action(&case.lease, &original),
        Err(AccessibilitySourceError::Stale)
    ));
    assert_eq!(
        original.currentness().with_current(
            |_| true,
            || panic!("a later return cannot re-sign a failed callback")
        ),
        Err(AccessibilitySourceError::Stale)
    );
    case.source.return_event(&case.lease, &original).unwrap();
    case.click(proof.node(case.control).unwrap());
    let current = case.pop();
    let action = case.source.claim_action(&case.lease, &current).unwrap();
    action.with_current(|_| false, || ()).unwrap();
    case.source.return_action(&case.lease, &current).unwrap();
    case.source.return_event(&case.lease, &current).unwrap();
}

struct ReadOnlyView {
    target: Vec<u8>,
    proof: Option<OriginalAccessibilityProof>,
    _storage: OriginalAccessibilityReadOnly,
}

#[test]
fn readonly_view_survives_record_and_association_release_without_native_receipts() {
    let case = Case::new();
    let export = case.export(case.control, case.control);
    case.submit(false, true);
    let proof = case.proof(&export);
    let target = vec![5; 257];
    let bytes = size_of::<ReadOnlyView>()
        .checked_add(target.capacity())
        .unwrap()
        .checked_add(proof.retained_bytes().unwrap())
        .unwrap();
    let before = case.source.owned_bytes().unwrap();
    let storage = case.source.reserve_readonly(&case.lease, bytes).unwrap();
    let charge = bytes + size_of::<OriginalAccessibilityReadOnly>();
    assert_eq!(case.source.owned_bytes(), Some(before + charge));
    let view = Arc::new(ReadOnlyView {
        target,
        proof: Some(proof),
        _storage: storage,
    });
    let borrowed = Arc::clone(&view);
    assert_eq!(
        case.source.birth.readonly_bytes.load(Ordering::Acquire),
        charge
    );

    let initial = case.source.retire_export(&export, false).unwrap();
    assert!(initial.admission_revoked && initial.actions_returned && initial.callbacks_returned);
    assert!(
        !initial.export_withdrawn,
        "a CPU view cannot invent the SDK withdrawal"
    );
    case.submit(false, true);
    let returned = case.source.retire_export(&export, false).unwrap();
    assert!(returned.export_withdrawn && returned.actions_returned && returned.callbacks_returned);
    assert!(
        case.source
            .retire(&case.lease)
            .unwrap()
            .association_released
    );
    assert_eq!(case.source.observation().unwrap().records, 0);
    assert!(!view.proof.as_ref().unwrap().is_current());
    assert_eq!(view.target.len(), 257);
    assert_eq!(
        case.source.birth.readonly_bytes.load(Ordering::Acquire),
        charge
    );

    let without_view = case.source.owned_bytes().unwrap() - charge;
    let limits = AccessibilitySourceLimits {
        max_source_bytes: without_view,
        max_queued_events: 1,
        max_event_bytes: 4096,
    };
    assert!(
        matches!(
            case.source.bind_native_id(WindowId::dummy(), limits),
            Err(AccessibilitySourceError::Capacity)
        ),
        "the same birth retains old CPU bytes across native association reuse"
    );
    drop(view);
    assert_eq!(
        case.source.birth.readonly_bytes.load(Ordering::Acquire),
        charge
    );
    drop(borrowed);
    assert_eq!(case.source.birth.readonly_bytes.load(Ordering::Acquire), 0);
    assert_eq!(case.source.owned_bytes(), Some(without_view));
    let next = case
        .source
        .bind_native_id(WindowId::dummy(), limits)
        .unwrap();
    assert!(case.source.retire(&next).unwrap().association_released);
}

#[test]
fn readonly_negative_view_reserves_old_and_next_until_their_actual_last_owner_returns() {
    let case = Case::new();
    let target = vec![8; 113];
    let bytes = size_of::<ReadOnlyView>() + target.capacity();
    let base = case.source.owned_bytes().unwrap();
    let charge = bytes + size_of::<OriginalAccessibilityReadOnly>();
    {
        let mut state = case.source.state.lock().unwrap();
        state.association.as_mut().unwrap().limits.max_source_bytes = base + charge;
    }
    let storage = case.source.reserve_readonly(&case.lease, bytes).unwrap();
    let view = Arc::new(ReadOnlyView {
        target,
        proof: None,
        _storage: storage,
    });
    assert_eq!(case.source.owned_bytes(), Some(base + charge));
    assert!(matches!(
        case.source.reserve_readonly(&case.lease, bytes),
        Err(AccessibilitySourceError::Capacity)
    ));
    assert_eq!(
        case.source.birth.readonly_bytes.load(Ordering::Acquire),
        charge
    );
    let borrowed = Arc::clone(&view);
    drop(view);
    assert!(matches!(
        case.source.reserve_readonly(&case.lease, bytes),
        Err(AccessibilitySourceError::Capacity)
    ));
    assert!(borrowed.proof.is_none());
    assert_eq!(borrowed.target.len(), 113);
    drop(borrowed);
    assert_eq!(case.source.owned_bytes(), Some(base));
    let next = case.source.reserve_readonly(&case.lease, bytes).unwrap();
    assert_eq!(case.source.owned_bytes(), Some(base + charge));
    drop(next);
    assert_eq!(case.source.owned_bytes(), Some(base));
}

#[test]
fn readonly_storage_busy_or_overflow_acquires_nothing_and_drop_changes_no_native_facts() {
    let case = Case::new();
    let before = case.source.owned_bytes().unwrap();
    assert!(matches!(
        case.source.reserve_readonly(&case.lease, usize::MAX),
        Err(AccessibilitySourceError::Capacity)
    ));
    assert_eq!(case.source.owned_bytes(), Some(before));
    {
        let _held = case.source.state.lock().unwrap();
        assert!(matches!(
            case.source.reserve_readonly(&case.lease, 1),
            Err(AccessibilitySourceError::Busy)
        ));
    }
    assert_eq!(case.source.owned_bytes(), Some(before));
    let export = case.export(case.control, case.control);
    case.submit(false, true);
    let storage = case.source.reserve_readonly(&case.lease, 256).unwrap();
    let native_before = case.source.observation().unwrap();
    drop(storage);
    let native_after = case.source.observation().unwrap();
    assert_eq!(native_after.records, native_before.records);
    assert_eq!(native_after.live_exports, native_before.live_exports);
    assert_eq!(
        native_after.withdrawn_exports,
        native_before.withdrawn_exports
    );
    assert_eq!(
        native_after.action_borrowers,
        native_before.action_borrowers
    );
    assert_eq!(native_after.held_events, native_before.held_events);
    assert_eq!(
        native_after.callback_inflight,
        native_before.callback_inflight
    );
    assert_eq!(
        native_after.effect_borrowers,
        native_before.effect_borrowers
    );
    assert!(case.proof(&export).is_current());
}

//! Original adapter-owned export and callback custody.
use super::mapping;
use accesskit::{Action, ActionData, ActionRequest, NodeId, TreeId, TreeUpdate};
use bevy_ecs::entity::Entity;
use std::{
    any::Any,
    collections::VecDeque,
    fmt,
    num::NonZeroU64,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex,
    },
};
use winit::window::{Window, WindowId};

static NEXT_WIRE_ID: AtomicU64 = AtomicU64::new(1);

pub(super) fn wire_id() -> Result<NodeId, AccessibilitySourceError> {
    let mut id = NEXT_WIRE_ID.load(Ordering::Relaxed);
    loop {
        let next = id
            .checked_add(1)
            .ok_or(AccessibilitySourceError::Exhausted)?;
        match NEXT_WIRE_ID.compare_exchange_weak(id, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Ok(NodeId(id)),
            Err(actual) => id = actual,
        }
    }
}

/// An actual original-source refusal; none of these is a native return receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessibilitySourceError {
    /// The original source is temporarily borrowed.
    Busy,
    /// The original native birth or export has been revoked.
    Closed,
    /// The frozen original association no longer matches.
    Stale,
    /// The adapter has not actually submitted this export.
    Inactive,
    /// The request or supplied association is unsupported.
    Unsupported,
    /// The explicit source capacity cannot hold the acquisition.
    Capacity,
    /// An original monotonic identity cannot be advanced.
    Exhausted,
    /// An original producer invariant is unavailable.
    Unavailable,
}

/// Explicit bounds supplied by the sole managed consumer.
#[derive(Clone, Copy, Debug)]
pub struct AccessibilitySourceLimits {
    /// All retained producer records, callback payloads and mappings.
    pub max_source_bytes: usize,
    /// Maximum original queue entries.
    pub max_queued_events: usize,
    /// Full retained bytes allowed for one callback.
    pub max_event_bytes: usize,
}

struct Birth {
    window: WindowId,
    entity: Entity,
    root: NodeId,
    callbacks: AtomicUsize,
    // Pure CPU observations can outlive records and native association release.
    readonly_bytes: AtomicUsize,
}

pub(crate) enum QueuedAction {
    Stock(ActionRequest),
    Managed(OriginalAccessibilityEvent),
}

pub(crate) struct ExportRecord {
    id: u64,
    association: u64,
    nodes: Vec<NodeId>,
    actions: Vec<Action>,
    payload: Arc<dyn Any + Send + Sync>,
    payload_bytes: usize,
    logical_root: NodeId,
    desired_revision: u64,
    committed: Option<Arc<ExportSnapshot>>,
    // Same original SDK transaction; its allocation is charged by inflight_bytes.
    inflight: Option<Arc<ExportSnapshot>>,
    pending: bool,
    closing: bool,
    revoked: bool,
    withdrawn: bool,
    ever_exported: bool,
    events: usize,
    authorities: usize,
    effects: usize,
}

struct ExportSnapshot {
    record: u64,
    revision: u64,
    mapping: Vec<(NodeId, NodeId)>,
    payload: Arc<dyn Any + Send + Sync>,
    payload_bytes: usize,
    actions: Vec<Action>,
    // Only the original updater's normal return can publish this receipt.
    submitted: AtomicBool,
}

impl ExportSnapshot {
    fn metadata_bytes(&self) -> Option<usize> {
        size_of::<Self>()
            .checked_add(
                self.mapping
                    .capacity()
                    .checked_mul(size_of::<(NodeId, NodeId)>())?,
            )?
            .checked_add(self.actions.capacity().checked_mul(size_of::<Action>())?)
    }

    fn owned_bytes(&self) -> Option<usize> {
        self.metadata_bytes()?.checked_add(self.payload_bytes)
    }
}

impl ExportRecord {
    fn callback_snapshot(&self) -> Option<&Arc<ExportSnapshot>> {
        self.inflight.as_ref().or(self.committed.as_ref())
    }

    fn owns_pending(&self, snapshot: &Arc<ExportSnapshot>) -> bool {
        !snapshot.submitted.load(Ordering::Acquire)
            && self
                .inflight
                .as_ref()
                .is_some_and(|pending| Arc::ptr_eq(pending, snapshot))
    }

    fn owned_bytes(&self) -> Option<usize> {
        let mut bytes = size_of::<Self>()
            .checked_add(self.payload_bytes)?
            .checked_add(self.nodes.capacity().checked_mul(size_of::<NodeId>())?)?
            .checked_add(self.actions.capacity().checked_mul(size_of::<Action>())?)?;
        if let Some(snapshot) = &self.committed {
            bytes = bytes.checked_add(snapshot.metadata_bytes()?)?;
            // A pending input can coexist with the SDK's previous payload.
            bytes = bytes.checked_add(if Arc::ptr_eq(&self.payload, &snapshot.payload) {
                snapshot.payload_bytes.saturating_sub(self.payload_bytes)
            } else {
                snapshot.payload_bytes
            })?;
        }
        Some(bytes)
    }
}

pub(super) struct SourceAssociation {
    id: u64,
    limits: AccessibilitySourceLimits,
    closing: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct NodeMapping {
    pub(super) internal: NodeId,
    pub(super) wire: NodeId,
    pub(super) record: Option<u64>,
}

/// The original handler's one queue, export set and adapter incarnation.
pub struct WinitActionRequestHandler {
    birth: Arc<Birth>,
    pub(crate) queue: VecDeque<QueuedAction>,
    association: Option<SourceAssociation>,
    next_association: u64,
    next_record: u64,
    next_sequence: u64,
    event_bytes: usize,
    pub(crate) records: Vec<ExportRecord>,
    pub(crate) mapping: Vec<NodeMapping>,
    pub(crate) active: bool,
    pub(crate) native_closed: bool,
    pub(crate) transaction: u64,
    export_inflight: bool,
    inflight_bytes: usize,
    pub(crate) invalid: bool,
}

/// Bounded diagnostics read directly from the original producer. These counts
/// are observations, never action authority or substitutes for return receipts.
#[derive(Clone, Copy, Debug)]
pub struct AccessibilitySourceObservation {
    /// Native creation-time wire ROOT, unchanged by App queue takeover.
    pub wire_root: NodeId,
    /// The original queue currently has its exclusive managed consumer.
    pub managed: bool,
    /// The most recent SDK update actually invoked its updater and returned.
    pub active: bool,
    /// Original native-window revocation was observed.
    pub native_closed: bool,
    /// Current retained original export records; no historical tombstones.
    pub records: usize,
    /// Original input revisions awaiting actual export.
    pub pending_exports: usize,
    /// Current submitted, admitted records.
    pub live_exports: usize,
    /// Records whose external action admission is revoked.
    pub closing_exports: usize,
    /// Records retaining an actual withdrawal or never-submitted receipt.
    pub withdrawn_exports: usize,
    /// Events still in the original queue.
    pub queued_events: usize,
    /// Original events moved to the sole consumer but not returned.
    pub held_events: usize,
    /// Original claimed action authorities not yet returned.
    pub action_borrowers: usize,
    /// Actual native callback bodies entered but not yet returned.
    pub callback_inflight: usize,
    /// Synchronous source/root effect borrowers still executing.
    pub effect_borrowers: usize,
    /// Full currently charged producer bytes, including held callback captures.
    pub retained_bytes: usize,
}

/// A borrowing capability for the handler created with the original adapter.
#[derive(Clone)]
pub struct OriginalAccessibilitySource {
    state: Arc<Mutex<WinitActionRequestHandler>>,
    birth: Arc<Birth>,
}

impl fmt::Debug for OriginalAccessibilitySource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OriginalAccessibilitySource")
            .finish_non_exhaustive()
    }
}

/// One exclusive original Context association. Explicit retirement is required.
pub struct OriginalAccessibilityLease {
    source: OriginalAccessibilitySource,
    association: u64,
    released: AtomicBool,
}

/// Storage reservation for one immutable read-only view of this original source.
/// Share the containing view, not a newly acquired reservation, when borrowing it.
/// Its destruction releases only CPU bytes and supplies no native return fact.
pub struct OriginalAccessibilityReadOnly {
    birth: Arc<Birth>,
    bytes: usize,
}

impl Drop for OriginalAccessibilityReadOnly {
    fn drop(&mut self) {
        let previous = self
            .birth
            .readonly_bytes
            .fetch_sub(self.bytes, Ordering::AcqRel);
        debug_assert!(previous >= self.bytes);
    }
}

/// One original export allocation; the producer owns its complete record.
#[derive(Clone)]
pub struct OriginalAccessibilityExport {
    source: OriginalAccessibilitySource,
    association: u64,
    record: u64,
}

impl fmt::Debug for OriginalAccessibilityExport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OriginalAccessibilityExport")
            .field("record", &self.record)
            .finish_non_exhaustive()
    }
}

/// A read-only observation made after the original adapter's actual return.
#[derive(Clone, Debug)]
pub enum AccessibilityExportObservation {
    /// Reserved or updating; no new submitted proof is available.
    Pending,
    /// A current, actually submitted export.
    Exported(OriginalAccessibilityProof),
    /// No active adapter accepted the update.
    Inactive,
    /// Admission is withdrawn and native withdrawal is still owed.
    Closing,
    /// The original producer completed withdrawal or never submitted this record.
    Withdrawn,
    /// The original state cannot currently be observed.
    Unknown,
}

/// Original exporter evidence, including its live revocation source.
#[derive(Clone)]
pub struct OriginalAccessibilityProof {
    export: OriginalAccessibilityExport,
    snapshot: Arc<ExportSnapshot>,
}

impl fmt::Debug for OriginalAccessibilityProof {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OriginalAccessibilityProof")
            .field("record", &self.snapshot.record)
            .field("revision", &self.snapshot.revision)
            .finish_non_exhaustive()
    }
}

impl OriginalAccessibilityProof {
    /// Complete logical storage kept alive by this read-only proof, including
    /// its frozen snapshot. A view reserves this even when a live record shares
    /// the snapshot, so record replacement/removal never refunds a live view.
    pub fn retained_bytes(&self) -> Option<usize> {
        size_of::<Self>().checked_add(self.snapshot.owned_bytes()?)
    }

    /// Check the same producer record, rather than a current entity lookup.
    pub fn is_current(&self) -> bool {
        let Ok(state) = self.export.source.state.try_lock() else {
            return false;
        };
        state.active
            && !state.native_closed
            && state.records.iter().any(|record| {
                record.id == self.export.record
                    && !record.closing
                    && !record.revoked
                    && !record.pending
                    && record
                        .committed
                        .as_ref()
                        .is_some_and(|actual| Arc::ptr_eq(actual, &self.snapshot))
            })
    }
    /// The actual submitted mapping for this original export.
    pub fn node(&self, internal: NodeId) -> Option<NodeId> {
        self.snapshot
            .mapping
            .iter()
            .find(|(id, _)| *id == internal)
            .map(|(_, wire)| *wire)
    }
    /// The frozen input payload submitted with this exact revision.
    pub fn payload(&self) -> &(dyn Any + Send + Sync) {
        self.snapshot.payload.as_ref()
    }
    /// Original submitted revision, not a native callback acknowledgement.
    pub fn revision(&self) -> u64 {
        self.snapshot.revision
    }
}

struct EventCapture {
    source: OriginalAccessibilitySource,
    association: u64,
    record: u64,
    snapshot: Arc<ExportSnapshot>,
    root_snapshot: Arc<ExportSnapshot>,
    root_record: u64,
    request: ActionRequest,
    internal_request: ActionRequest,
    sequence: NonZeroU64,
    bytes: usize,
    status: AtomicUsize,
}

/// The same callback capture moves from the original queue to its one consumer.
pub struct OriginalAccessibilityEvent {
    capture: Arc<EventCapture>,
}

/// A cloneable currentness view; it neither takes nor returns event custody.
#[derive(Clone)]
pub struct OriginalAccessibilityAction {
    capture: Arc<EventCapture>,
}

impl OriginalAccessibilityEvent {
    /// The unmodified wire request captured at callback ingress.
    pub fn request(&self) -> &ActionRequest {
        &self.capture.request
    }
    /// Same request with its frozen wire references translated back to the original tree.
    pub fn internal_request(&self) -> &ActionRequest {
        &self.capture.internal_request
    }
    /// Original producer sequence.
    pub fn sequence(&self) -> NonZeroU64 {
        self.capture.sequence
    }
    /// Full retained event charge.
    pub fn bytes(&self) -> usize {
        self.capture.bytes
    }
    /// The exact export input captured by the callback.
    pub fn payload(&self) -> &(dyn Any + Send + Sync) {
        self.capture.snapshot.payload.as_ref()
    }
    /// This view preserves the original callback capture; it creates no authority.
    pub fn currentness(&self) -> OriginalAccessibilityAction {
        OriginalAccessibilityAction {
            capture: Arc::clone(&self.capture),
        }
    }
}

struct EffectBorrow {
    source: OriginalAccessibilitySource,
    record: u64,
    root: u64,
}
impl Drop for EffectBorrow {
    fn drop(&mut self) {
        let mut state = self
            .source
            .state
            .lock()
            .expect("original accessibility effect return");
        let record = state
            .records
            .iter_mut()
            .find(|record| record.id == self.record)
            .expect("entered accessibility export retained until return");
        record.effects -= 1;
        if self.root != self.record {
            state
                .records
                .iter_mut()
                .find(|record| record.id == self.root)
                .expect("borrowed logical root retained until return")
                .effects -= 1;
        }
    }
}

/// Frozen read-only qualification inputs from the one original record set.
/// This view exists only during an acquired synchronous effect borrower.
pub struct AccessibilityCurrent<'a> {
    /// Original callback target, never re-signed to a later evaluation.
    pub captured: &'a (dyn Any + Send + Sync),
    /// Current reads for the same original installation.
    pub current: &'a (dyn Any + Send + Sync),
    /// Callback-time logical root of this installation.
    pub captured_root: &'a (dyn Any + Send + Sync),
    /// Current reads of the same, still-live logical root incarnation.
    pub current_root: &'a (dyn Any + Send + Sync),
    /// Only this child presentation is closing; its root is still live.
    pub presentation_withdrawn: bool,
}

impl OriginalAccessibilityAction {
    /// Borrow the original revocation gate for one synchronous effect.
    ///
    /// The original lock freezes the target and logical root and acquires the
    /// borrower before it is released. The pure application predicate may only
    /// read its already-adopted group lineage; it must not borrow World, Host or
    /// the source. No producer lock survives qualification or the actual effect.
    pub fn with_current<R>(
        &self,
        continuation: impl FnOnce(AccessibilityCurrent<'_>) -> bool,
        effect: impl FnOnce() -> R,
    ) -> Result<R, AccessibilitySourceError> {
        let capture = &self.capture;
        let (current, root, closing, exact, borrow) = {
            let mut state = capture
                .source
                .state
                .try_lock()
                .map_err(|_| AccessibilitySourceError::Busy)?;
            let association = state
                .association
                .as_ref()
                .ok_or(AccessibilitySourceError::Closed)?;
            if state.native_closed
                || association.closing
                || association.id != capture.association
                || !matches!(capture.status.load(Ordering::Acquire), 1 | 2)
            {
                return Err(AccessibilitySourceError::Closed);
            }
            state.check_capture_submission(capture)?;
            let root = state
                .records
                .iter()
                .find(|record| record.id == capture.root_record)
                .ok_or(AccessibilitySourceError::Stale)?;
            if root.revoked || root.closing {
                return Err(AccessibilitySourceError::Closed);
            }
            let root_exact = !root.pending
                && root
                    .committed
                    .as_ref()
                    .is_some_and(|value| Arc::ptr_eq(value, &capture.root_snapshot));
            let root_effects = root
                .effects
                .checked_add(1)
                .ok_or(AccessibilitySourceError::Capacity)?;
            let root = Arc::clone(&root.payload);
            let record = state
                .records
                .iter_mut()
                .find(|record| record.id == capture.record)
                .ok_or(AccessibilitySourceError::Stale)?;
            if record.revoked {
                return Err(AccessibilitySourceError::Closed);
            }
            let exact = root_exact
                && !record.closing
                && !record.pending
                && record
                    .committed
                    .as_ref()
                    .is_some_and(|value| Arc::ptr_eq(value, &capture.snapshot));
            record.effects = record
                .effects
                .checked_add(1)
                .ok_or(AccessibilitySourceError::Capacity)?;
            let current = Arc::clone(&record.payload);
            let closing = record.closing;
            if capture.root_record != capture.record {
                state
                    .records
                    .iter_mut()
                    .find(|record| record.id == capture.root_record)
                    .expect("validated original logical root")
                    .effects = root_effects;
            }
            (
                current,
                root,
                closing,
                exact,
                EffectBorrow {
                    source: capture.source.clone(),
                    record: capture.record,
                    root: capture.root_record,
                },
            )
        };
        if !exact
            && !continuation(AccessibilityCurrent {
                captured: capture.snapshot.payload.as_ref(),
                current: current.as_ref(),
                captured_root: capture.root_snapshot.payload.as_ref(),
                current_root: root.as_ref(),
                presentation_withdrawn: closing,
            })
        {
            drop(borrow);
            return Err(AccessibilitySourceError::Stale);
        }
        let result = effect();
        drop(borrow);
        Ok(result)
    }
}

/// Independent facts from the original export owner.
#[derive(Clone, Copy, Debug)]
pub struct AccessibilityExportRetirement {
    /// Admission has actually been revoked.
    pub admission_revoked: bool,
    /// Original event, action and synchronous effect borrowers have returned.
    pub actions_returned: bool,
    /// The actual callback body has returned.
    pub callbacks_returned: bool,
    /// A real submitted update withdrew the export, or it was never submitted.
    pub export_withdrawn: bool,
}

/// Independent facts from the original Context association owner.
#[derive(Clone, Copy, Debug)]
pub struct AccessibilitySourceRetirement {
    /// The association no longer admits callback actions.
    pub admission_revoked: bool,
    /// The original queue and all held events are returned.
    pub queued_events_returned: bool,
    /// Original callback bodies have returned.
    pub callbacks_returned: bool,
    /// The original association has actually been removed.
    pub association_released: bool,
}

impl WinitActionRequestHandler {
    pub(super) fn new(
        window: &Window,
        entity: Entity,
    ) -> Result<Arc<Mutex<Self>>, AccessibilitySourceError> {
        Self::new_for_native_id(window.id(), entity)
    }
    fn new_for_native_id(
        window: WindowId,
        entity: Entity,
    ) -> Result<Arc<Mutex<Self>>, AccessibilitySourceError> {
        let root = wire_id()?;
        Ok(Arc::new(Mutex::new(Self {
            birth: Arc::new(Birth {
                window,
                entity,
                root,
                callbacks: AtomicUsize::new(0),
                readonly_bytes: AtomicUsize::new(0),
            }),
            queue: VecDeque::new(),
            association: None,
            next_association: 0,
            next_record: 0,
            next_sequence: 0,
            event_bytes: 0,
            records: Vec::new(),
            mapping: vec![NodeMapping {
                internal: NodeId(entity.to_bits()),
                wire: root,
                record: None,
            }],
            active: false,
            native_closed: false,
            transaction: 0,
            export_inflight: false,
            inflight_bytes: 0,
            invalid: false,
        })))
    }

    pub(super) fn source(state: &Arc<Mutex<Self>>) -> OriginalAccessibilitySource {
        let birth = Arc::clone(&state.lock().expect("original accessibility creation").birth);
        OriginalAccessibilitySource {
            state: Arc::clone(state),
            birth,
        }
    }
    pub(super) fn root(&self) -> NodeId {
        self.birth.root
    }
    pub(super) fn managed(&self) -> bool {
        self.association.is_some()
    }

    pub(super) fn revoke_native(&mut self) {
        self.active = false;
        self.native_closed = true;
        for record in &mut self.records {
            record.revoked = true;
            record.closing = true;
        }
    }

    pub(super) fn deactivate(&mut self) {
        self.active = false;
        for record in &mut self.records {
            record.revoked = true;
            record.closing = true;
        }
    }

    fn retained_bytes(&self) -> Option<usize> {
        let base = size_of::<Self>()
            .checked_add(size_of::<Birth>())?
            .checked_add(
                (self.records.capacity() - self.records.len())
                    .checked_mul(size_of::<ExportRecord>())?,
            )?
            .checked_add(
                self.mapping
                    .capacity()
                    .checked_mul(size_of::<NodeMapping>())?,
            )?
            .checked_add(
                self.queue
                    .capacity()
                    .checked_mul(size_of::<QueuedAction>())?,
            )?
            .checked_add(self.event_bytes)?
            .checked_add(self.birth.readonly_bytes.load(Ordering::Acquire))?
            .checked_add(self.inflight_bytes)?;
        self.records.iter().try_fold(base, |bytes, record| {
            bytes.checked_add(record.owned_bytes()?)
        })
    }

    fn check_capture_submission(
        &self,
        capture: &EventCapture,
    ) -> Result<(), AccessibilitySourceError> {
        if self.native_closed
            || self.association.as_ref().is_none_or(|association| {
                association.closing || association.id != capture.association
            })
        {
            return Err(AccessibilitySourceError::Closed);
        }
        let mut pending = false;
        let mut unsubmitted = false;
        for (id, snapshot) in [
            (capture.record, &capture.snapshot),
            (capture.root_record, &capture.root_snapshot),
        ] {
            let record = self
                .records
                .iter()
                .find(|record| record.id == id)
                .ok_or(AccessibilitySourceError::Stale)?;
            if record.revoked || (id == capture.root_record && record.closing) {
                return Err(AccessibilitySourceError::Closed);
            }
            pending |= record.owns_pending(snapshot);
            unsubmitted |= !snapshot.submitted.load(Ordering::Acquire);
        }
        if pending {
            return Err(AccessibilitySourceError::Busy);
        }
        if unsubmitted {
            return Err(if self.active {
                AccessibilitySourceError::Stale
            } else {
                AccessibilitySourceError::Inactive
            });
        }
        if !self.active {
            return Err(AccessibilitySourceError::Inactive);
        }
        Ok(())
    }

    fn check_capacity(&self, additional: Option<usize>) -> Result<(), AccessibilitySourceError> {
        if let Some(association) = &self.association {
            if additional
                .and_then(|bytes| self.retained_bytes()?.checked_add(bytes))
                .is_none_or(|bytes| bytes > association.limits.max_source_bytes)
            {
                return Err(AccessibilitySourceError::Capacity);
            }
        }
        Ok(())
    }
}

impl OriginalAccessibilitySource {
    /// Observe the same original finite records without creating export authority.
    pub fn observation(&self) -> Option<AccessibilitySourceObservation> {
        let state = self.state.try_lock().ok()?;
        let queued = state
            .queue
            .iter()
            .filter(|event| matches!(event, QueuedAction::Managed(_)))
            .count();
        let events = state
            .records
            .iter()
            .try_fold(0usize, |n, record| n.checked_add(record.events))?;
        Some(AccessibilitySourceObservation {
            wire_root: state.birth.root,
            managed: state.managed(),
            active: state.active,
            native_closed: state.native_closed,
            records: state.records.len(),
            pending_exports: state
                .records
                .iter()
                .filter(|record| record.pending && !record.closing)
                .count(),
            live_exports: state
                .records
                .iter()
                .filter(|record| {
                    state.active
                        && !record.closing
                        && !record.revoked
                        && !record.pending
                        && record.committed.is_some()
                })
                .count(),
            closing_exports: state.records.iter().filter(|record| record.closing).count(),
            withdrawn_exports: state
                .records
                .iter()
                .filter(|record| record.withdrawn)
                .count(),
            queued_events: queued,
            held_events: events.checked_sub(queued)?,
            action_borrowers: state
                .records
                .iter()
                .try_fold(0usize, |n, record| n.checked_add(record.authorities))?,
            callback_inflight: state.birth.callbacks.load(Ordering::Acquire),
            effect_borrowers: state
                .records
                .iter()
                .try_fold(0usize, |n, record| n.checked_add(record.effects))?,
            retained_bytes: state.retained_bytes()?,
        })
    }

    /// Actual retained producer charge at this original observation.
    pub fn owned_bytes(&self) -> Option<usize> {
        self.state.try_lock().ok()?.retained_bytes()
    }

    /// Reserve the complete target/state/proof allocation before creating a
    /// read-only consumer view. The supplied bytes exclude this guard's own
    /// inline size, which is charged here. Existing views keep their reservations
    /// during replacement, native withdrawal and later association reuse.
    pub fn reserve_readonly(
        &self,
        lease: &OriginalAccessibilityLease,
        bytes: usize,
    ) -> Result<OriginalAccessibilityReadOnly, AccessibilitySourceError> {
        let state = self
            .state
            .try_lock()
            .map_err(|_| AccessibilitySourceError::Busy)?;
        self.check_lease(lease, &state)?;
        let bytes = bytes
            .checked_add(size_of::<OriginalAccessibilityReadOnly>())
            .ok_or(AccessibilitySourceError::Capacity)?;
        state.check_capacity(Some(bytes))?;
        // Every increment holds the same original state mutex. Concurrent Drop
        // can only reduce this amount; it cannot invalidate the checked budget.
        self.birth
            .readonly_bytes
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                current.checked_add(bytes)
            })
            .map_err(|_| AccessibilitySourceError::Capacity)?;
        Ok(OriginalAccessibilityReadOnly {
            birth: Arc::clone(&self.birth),
            bytes,
        })
    }

    /// Full original export record charge, including its frozen target and mapping.
    pub fn export_bytes(&self, export: &OriginalAccessibilityExport) -> Option<usize> {
        let state = self.state.try_lock().ok()?;
        let record = &state.records[self.export_index(export, &state).ok()?];
        record
            .owned_bytes()?
            .checked_add(record.nodes.len().checked_mul(size_of::<NodeMapping>())?)
    }

    /// Take the queue belonging to this exact creation-time native birth once.
    pub fn bind(
        &self,
        native: &Window,
        limits: AccessibilitySourceLimits,
    ) -> Result<OriginalAccessibilityLease, AccessibilitySourceError> {
        self.bind_native_id(native.id(), limits)
    }

    fn bind_native_id(
        &self,
        native: WindowId,
        limits: AccessibilitySourceLimits,
    ) -> Result<OriginalAccessibilityLease, AccessibilitySourceError> {
        let mut state = self
            .state
            .try_lock()
            .map_err(|_| AccessibilitySourceError::Busy)?;
        if state.birth.window != native || state.native_closed {
            return Err(AccessibilitySourceError::Stale);
        }
        if state.association.is_some() {
            return Err(AccessibilitySourceError::Busy);
        }
        if limits.max_source_bytes == 0
            || limits.max_queued_events == 0
            || limits.max_event_bytes == 0
            || state
                .retained_bytes()
                .is_none_or(|bytes| bytes > limits.max_source_bytes)
        {
            return Err(AccessibilitySourceError::Capacity);
        }
        let id = state
            .next_association
            .checked_add(1)
            .ok_or(AccessibilitySourceError::Exhausted)?;
        state.next_association = id;
        // Stock requests predate managed attribution and are rejected in place.
        state.queue.clear();
        state.association = Some(SourceAssociation {
            id,
            limits,
            closing: false,
        });
        Ok(OriginalAccessibilityLease {
            source: self.clone(),
            association: id,
            released: AtomicBool::new(false),
        })
    }

    fn check_lease(
        &self,
        lease: &OriginalAccessibilityLease,
        state: &WinitActionRequestHandler,
    ) -> Result<(), AccessibilitySourceError> {
        if !Arc::ptr_eq(&self.state, &lease.source.state)
            || state
                .association
                .as_ref()
                .is_none_or(|value| value.id != lease.association)
        {
            return Err(AccessibilitySourceError::Stale);
        }
        Ok(())
    }

    /// Reserve an export in the original producer, without claiming a submitted tree.
    pub fn reserve_export(
        &self,
        lease: &OriginalAccessibilityLease,
        nodes: Vec<NodeId>,
        actions: Vec<Action>,
        payload: Arc<dyn Any + Send + Sync>,
        payload_bytes: usize,
        logical_root: NodeId,
    ) -> Result<OriginalAccessibilityExport, AccessibilitySourceError> {
        let mut state = self
            .state
            .try_lock()
            .map_err(|_| AccessibilitySourceError::Busy)?;
        self.check_lease(lease, &state)?;
        if state.association.as_ref().unwrap().closing || state.native_closed {
            return Err(AccessibilitySourceError::Closed);
        }
        if nodes.is_empty()
            || nodes.contains(&NodeId(state.birth.entity.to_bits()))
            || nodes
                .iter()
                .enumerate()
                .any(|(i, node)| nodes[..i].contains(node))
            || state
                .records
                .iter()
                .any(|record| record.nodes.iter().any(|node| nodes.contains(node)))
        {
            return Err(AccessibilitySourceError::Stale);
        }
        let id = state
            .next_record
            .checked_add(1)
            .ok_or(AccessibilitySourceError::Exhausted)?;
        let record = ExportRecord {
            id,
            association: lease.association,
            nodes,
            actions,
            payload,
            payload_bytes,
            logical_root,
            desired_revision: 1,
            committed: None,
            inflight: None,
            pending: true,
            closing: false,
            revoked: false,
            withdrawn: false,
            ever_exported: false,
            events: 0,
            authorities: 0,
            effects: 0,
        };
        let mapping_len = state
            .mapping
            .iter()
            .filter(|entry| !record.nodes.contains(&entry.internal))
            .count()
            .checked_add(record.nodes.len())
            .ok_or(AccessibilitySourceError::Capacity)?;
        let records_len = if state.records.len() == state.records.capacity() {
            state
                .records
                .len()
                .checked_add(1)
                .ok_or(AccessibilitySourceError::Capacity)?
        } else {
            0
        };
        let charge = |mapping_capacity: usize, records_capacity: usize| {
            record
                .owned_bytes()?
                .checked_add(mapping_capacity.checked_mul(size_of::<NodeMapping>())?)?
                .checked_add(records_capacity.checked_mul(size_of::<ExportRecord>())?)
        };
        // Build a bounded replacement before moving the original table. A refusal
        // leaves its export records, mappings and payloads untouched.
        state.check_capacity(charge(mapping_len, records_len))?;
        let mut mapping = Vec::new();
        mapping
            .try_reserve_exact(mapping_len)
            .map_err(|_| AccessibilitySourceError::Capacity)?;
        let mut records = Vec::new();
        records
            .try_reserve_exact(records_len)
            .map_err(|_| AccessibilitySourceError::Capacity)?;
        state.check_capacity(charge(mapping.capacity(), records.capacity()))?;
        mapping.extend(
            state
                .mapping
                .iter()
                .filter(|entry| !record.nodes.contains(&entry.internal))
                .copied(),
        );
        for internal in &record.nodes {
            mapping.push(NodeMapping {
                internal: *internal,
                wire: wire_id()?,
                record: Some(id),
            });
        }
        if records_len != 0 {
            records.append(&mut state.records);
            state.records = records;
        }
        state.mapping = mapping;
        state.next_record = id;
        state.records.push(record);
        Ok(OriginalAccessibilityExport {
            source: self.clone(),
            association: lease.association,
            record: id,
        })
    }

    /// Refresh reads of the same installation; callers must establish its unchanged incarnation.
    pub fn update_export(
        &self,
        lease: &OriginalAccessibilityLease,
        export: &OriginalAccessibilityExport,
        nodes: Vec<NodeId>,
        actions: Vec<Action>,
        payload: Arc<dyn Any + Send + Sync>,
        payload_bytes: usize,
    ) -> Result<(), AccessibilitySourceError> {
        let mut state = self
            .state
            .try_lock()
            .map_err(|_| AccessibilitySourceError::Busy)?;
        self.check_lease(lease, &state)?;
        let index = self.export_index(export, &state)?;
        if state.native_closed || state.records[index].closing || state.records[index].revoked {
            return Err(AccessibilitySourceError::Closed);
        }
        if state.export_inflight {
            return Err(AccessibilitySourceError::Busy);
        }
        if nodes.is_empty()
            || nodes[0] != state.records[index].nodes[0]
            || nodes.contains(&NodeId(state.birth.entity.to_bits()))
            || nodes
                .iter()
                .enumerate()
                .any(|(i, node)| nodes[..i].contains(node))
            || state.records.iter().any(|record| {
                record.id != export.record && record.nodes.iter().any(|node| nodes.contains(node))
            })
        {
            return Err(AccessibilitySourceError::Stale);
        }
        let revision = state.records[index]
            .desired_revision
            .checked_add(1)
            .ok_or(AccessibilitySourceError::Exhausted)?;
        let changed_members = nodes.len() != state.records[index].nodes.len()
            || nodes
                .iter()
                .any(|node| !state.records[index].nodes.contains(node));
        let retained = |entry: &&NodeMapping| {
            if entry.record == Some(export.record) {
                nodes.contains(&entry.internal)
            } else {
                !nodes.contains(&entry.internal)
            }
        };
        let mapping_len = if changed_members {
            state
                .mapping
                .iter()
                .filter(retained)
                .count()
                .checked_add(
                    nodes
                        .iter()
                        .filter(|internal| {
                            !state.mapping.iter().any(|entry| {
                                entry.internal == **internal && entry.record == Some(export.record)
                            })
                        })
                        .count(),
                )
                .ok_or(AccessibilitySourceError::Capacity)?
        } else {
            0
        };
        let charge = |mapping_capacity: usize| {
            payload_bytes
                .checked_add(nodes.capacity().checked_mul(size_of::<NodeId>())?)?
                .checked_add(actions.capacity().checked_mul(size_of::<Action>())?)?
                .checked_add(mapping_capacity.checked_mul(size_of::<NodeMapping>())?)
        };
        state.check_capacity(charge(mapping_len))?;
        let mut mapping = Vec::new();
        if changed_members {
            mapping
                .try_reserve_exact(mapping_len)
                .map_err(|_| AccessibilitySourceError::Capacity)?;
            state.check_capacity(charge(mapping.capacity()))?;
            mapping.extend(state.mapping.iter().filter(retained).copied());
            for internal in &nodes {
                if !mapping.iter().any(|entry| entry.internal == *internal) {
                    mapping.push(NodeMapping {
                        internal: *internal,
                        wire: wire_id()?,
                        record: Some(export.record),
                    });
                }
            }
            state.mapping = mapping;
        }
        let record = &mut state.records[index];
        record.nodes = nodes;
        record.actions = actions;
        record.payload = payload;
        record.payload_bytes = payload_bytes;
        record.desired_revision = revision;
        record.pending = true;
        Ok(())
    }

    fn export_index(
        &self,
        export: &OriginalAccessibilityExport,
        state: &WinitActionRequestHandler,
    ) -> Result<usize, AccessibilitySourceError> {
        if !Arc::ptr_eq(&self.state, &export.source.state) {
            return Err(AccessibilitySourceError::Stale);
        }
        state
            .records
            .iter()
            .position(|record| {
                record.id == export.record && record.association == export.association
            })
            .ok_or(AccessibilitySourceError::Stale)
    }

    /// Observe the producer after the adapter's actual update return.
    pub fn observe_export(
        &self,
        export: &OriginalAccessibilityExport,
    ) -> AccessibilityExportObservation {
        let Ok(state) = self.state.try_lock() else {
            return AccessibilityExportObservation::Unknown;
        };
        let Ok(index) = self.export_index(export, &state) else {
            return AccessibilityExportObservation::Unknown;
        };
        let record = &state.records[index];
        if record.withdrawn {
            return AccessibilityExportObservation::Withdrawn;
        }
        if record.closing {
            return AccessibilityExportObservation::Closing;
        }
        if record
            .inflight
            .as_ref()
            .is_some_and(|snapshot| record.owns_pending(snapshot))
        {
            return AccessibilityExportObservation::Pending;
        }
        if !state.active {
            return AccessibilityExportObservation::Inactive;
        }
        if record.pending {
            return AccessibilityExportObservation::Pending;
        }
        record
            .committed
            .as_ref()
            .map_or(AccessibilityExportObservation::Pending, |snapshot| {
                AccessibilityExportObservation::Exported(OriginalAccessibilityProof {
                    export: export.clone(),
                    snapshot: Arc::clone(snapshot),
                })
            })
    }

    /// Sole managed queue pop. The original event must be explicitly returned.
    pub fn poll(
        &self,
        lease: &OriginalAccessibilityLease,
        native: &Window,
    ) -> Result<Option<OriginalAccessibilityEvent>, AccessibilitySourceError> {
        self.poll_native_id(lease, native.id())
    }
    fn poll_native_id(
        &self,
        lease: &OriginalAccessibilityLease,
        native: WindowId,
    ) -> Result<Option<OriginalAccessibilityEvent>, AccessibilitySourceError> {
        let mut state = self
            .state
            .try_lock()
            .map_err(|_| AccessibilitySourceError::Busy)?;
        self.check_lease(lease, &state)?;
        if state.birth.window != native || state.native_closed {
            return Err(AccessibilitySourceError::Closed);
        }
        match state.queue.pop_front() {
            Some(QueuedAction::Managed(event)) => {
                event.capture.status.store(1, Ordering::Release);
                Ok(Some(event))
            }
            Some(QueuedAction::Stock(_)) => Err(AccessibilitySourceError::Unavailable),
            None => Ok(None),
        }
    }

    /// Claim authority only from this already-held callback once.
    pub fn claim_action(
        &self,
        lease: &OriginalAccessibilityLease,
        event: &OriginalAccessibilityEvent,
    ) -> Result<OriginalAccessibilityAction, AccessibilitySourceError> {
        let mut state = self
            .state
            .try_lock()
            .map_err(|_| AccessibilitySourceError::Busy)?;
        self.check_lease(lease, &state)?;
        let capture = &event.capture;
        if !Arc::ptr_eq(&self.state, &capture.source.state)
            || capture.association != lease.association
            || capture.status.load(Ordering::Acquire) != 1
        {
            return Err(AccessibilitySourceError::Stale);
        }
        state.check_capture_submission(capture)?;
        let record = state
            .records
            .iter_mut()
            .find(|record| record.id == capture.record)
            .ok_or(AccessibilitySourceError::Stale)?;
        if record.closing {
            return Err(AccessibilitySourceError::Closed);
        }
        record.authorities = record
            .authorities
            .checked_add(1)
            .ok_or(AccessibilitySourceError::Capacity)?;
        capture.status.store(2, Ordering::Release);
        Ok(event.currentness())
    }

    /// Return the original authority after its complete application group has retired.
    pub fn return_action(
        &self,
        lease: &OriginalAccessibilityLease,
        event: &OriginalAccessibilityEvent,
    ) -> Result<(), AccessibilitySourceError> {
        let mut state = self
            .state
            .try_lock()
            .map_err(|_| AccessibilitySourceError::Busy)?;
        self.check_lease(lease, &state)?;
        let capture = &event.capture;
        if !Arc::ptr_eq(&self.state, &capture.source.state)
            || capture.association != lease.association
            || capture.status.load(Ordering::Acquire) != 2
        {
            return Err(AccessibilitySourceError::Stale);
        }
        let record = state
            .records
            .iter_mut()
            .find(|record| record.id == capture.record)
            .ok_or(AccessibilitySourceError::Stale)?;
        if record.effects != 0 {
            return Err(AccessibilitySourceError::Busy);
        }
        record.authorities -= 1;
        capture.status.store(3, Ordering::Release);
        Ok(())
    }

    /// Return this original held event independently of native callback completion.
    pub fn return_event(
        &self,
        lease: &OriginalAccessibilityLease,
        event: &OriginalAccessibilityEvent,
    ) -> Result<(), AccessibilitySourceError> {
        let mut state = self
            .state
            .try_lock()
            .map_err(|_| AccessibilitySourceError::Busy)?;
        self.check_lease(lease, &state)?;
        let capture = &event.capture;
        if !Arc::ptr_eq(&self.state, &capture.source.state)
            || capture.association != lease.association
            || !matches!(capture.status.load(Ordering::Acquire), 1 | 3)
        {
            return Err(AccessibilitySourceError::Stale);
        }
        let record = state
            .records
            .iter_mut()
            .find(|record| record.id == capture.record)
            .ok_or(AccessibilitySourceError::Stale)?;
        record.events -= 1;
        state.event_bytes -= capture.bytes;
        capture.status.store(4, Ordering::Release);
        Ok(())
    }

    /// Revoke this record and request a real exporter withdrawal.
    /// Existing adopted groups may retain their original gate only for their own presentation close.
    pub fn retire_export(
        &self,
        export: &OriginalAccessibilityExport,
        preserve_adopted_group: bool,
    ) -> Result<AccessibilityExportRetirement, AccessibilitySourceError> {
        let mut state = self
            .state
            .try_lock()
            .map_err(|_| AccessibilitySourceError::Busy)?;
        let index = self.export_index(export, &state)?;
        let callbacks_returned = state.birth.callbacks.load(Ordering::Acquire) == 0;
        let inflight = state.export_inflight;
        let record = &mut state.records[index];
        record.closing = true;
        record.revoked |= !preserve_adopted_group;
        if !record.ever_exported && !inflight {
            record.withdrawn = true;
        }
        let facts = AccessibilityExportRetirement {
            admission_revoked: record.closing,
            actions_returned: record.events == 0 && record.authorities == 0 && record.effects == 0,
            callbacks_returned,
            export_withdrawn: record.withdrawn && !inflight,
        };
        if facts.actions_returned && facts.callbacks_returned && facts.export_withdrawn {
            let id = record.id;
            state.records.remove(index);
            state.mapping.retain(|mapping| mapping.record != Some(id));
        }
        Ok(facts)
    }

    /// Close only this Context association, retaining any unreturned native obligations.
    pub fn retire(
        &self,
        lease: &OriginalAccessibilityLease,
    ) -> Result<AccessibilitySourceRetirement, AccessibilitySourceError> {
        if lease.released.load(Ordering::Acquire) {
            return Ok(AccessibilitySourceRetirement {
                admission_revoked: true,
                queued_events_returned: true,
                callbacks_returned: true,
                association_released: true,
            });
        }
        let mut state = self
            .state
            .try_lock()
            .map_err(|_| AccessibilitySourceError::Busy)?;
        self.check_lease(lease, &state)?;
        state.association.as_mut().unwrap().closing = true;
        for record in &mut state.records {
            record.closing = true;
            record.revoked = true;
        }
        while let Some(event) = state.queue.pop_front() {
            if let QueuedAction::Managed(event) = event {
                if let Some(record) = state
                    .records
                    .iter_mut()
                    .find(|record| record.id == event.capture.record)
                {
                    record.events -= 1;
                }
                state.event_bytes -= event.capture.bytes;
                event.capture.status.store(4, Ordering::Release);
            }
        }
        let queued_events_returned = state.records.iter().all(|record| record.events == 0);
        let callbacks_returned = state.birth.callbacks.load(Ordering::Acquire) == 0;
        let association_released = queued_events_returned
            && callbacks_returned
            && state.records.is_empty()
            && !state.export_inflight;
        if association_released {
            state.association = None;
            lease.released.store(true, Ordering::Release);
        }
        Ok(AccessibilitySourceRetirement {
            admission_revoked: true,
            queued_events_returned,
            callbacks_returned,
            association_released,
        })
    }

    pub(super) fn enqueue(&self, mut request: ActionRequest) {
        let birth = Arc::clone(&self.birth);
        birth.callbacks.fetch_add(1, Ordering::AcqRel);
        struct Callback(Arc<Birth>);
        impl Drop for Callback {
            fn drop(&mut self) {
                self.0.callbacks.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let _callback = Callback(birth);
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        if state.native_closed {
            return;
        }
        let Some(association) = state.association.as_ref() else {
            // Stock Bevy consumers still receive their internal entity IDs.
            let Some(target) = state
                .mapping
                .iter()
                .find(|entry| entry.wire == request.target_node)
                .map(|entry| entry.internal)
            else {
                return;
            };
            request.target_node = target;
            if let Some(ActionData::SetTextSelection(selection)) = &mut request.data {
                for endpoint in [&mut selection.anchor, &mut selection.focus] {
                    let Some(id) = state
                        .mapping
                        .iter()
                        .find(|entry| entry.wire == endpoint.node)
                        .map(|entry| entry.internal)
                    else {
                        return;
                    };
                    endpoint.node = id;
                }
            }
            state.queue.push_back(QueuedAction::Stock(request));
            return;
        };
        if association.closing
            || (!state.active && !state.export_inflight)
            || request.target_tree != TreeId::ROOT
        {
            return;
        }
        let association_id = association.id;
        let limits = association.limits;
        if state.queue.len() >= limits.max_queued_events {
            return;
        }
        let Some(index) = state.records.iter().position(|record| {
            !record.closing
                && !record.revoked
                && record.callback_snapshot().is_some_and(|snapshot| {
                    snapshot
                        .mapping
                        .first()
                        .is_some_and(|(_, wire)| *wire == request.target_node)
                        && snapshot.actions.contains(&request.action)
                })
        }) else {
            return;
        };
        let record = &state.records[index];
        let Some(root) = state.records.iter().find(|root| {
            !root.closing && !root.revoked && root.nodes.first() == Some(&record.logical_root)
        }) else {
            return;
        };
        let Some(root_snapshot) = root.callback_snapshot().map(Arc::clone) else {
            return;
        };
        let root_record = root.id;
        let snapshot = Arc::clone(record.callback_snapshot().unwrap());
        let bytes = size_of::<EventCapture>()
            .checked_add(size_of::<OriginalAccessibilityEvent>())
            .and_then(|value| value.checked_add(snapshot.owned_bytes()?))
            .and_then(|value| {
                value.checked_add(if Arc::ptr_eq(&snapshot, &root_snapshot) {
                    0
                } else {
                    root_snapshot.owned_bytes()?
                })
            })
            .and_then(|value| {
                value.checked_add(match &request.data {
                    Some(ActionData::Value(text)) => text.len().checked_mul(2)?,
                    _ => 0,
                })
            });
        let Some(bytes) = bytes.filter(|bytes| *bytes <= limits.max_event_bytes) else {
            return;
        };
        let queue_len = if state.queue.len() == state.queue.capacity() {
            let Some(len) = state.queue.len().checked_add(1) else {
                return;
            };
            len
        } else {
            0
        };
        let charge =
            |capacity: usize| bytes.checked_add(capacity.checked_mul(size_of::<QueuedAction>())?);
        if state.check_capacity(charge(queue_len)).is_err() {
            return;
        }
        let mut queue = VecDeque::new();
        if queue_len != 0 {
            if queue.try_reserve_exact(queue_len).is_err()
                || state.check_capacity(charge(queue.capacity())).is_err()
            {
                return;
            }
        }
        let mut internal = request.clone();
        let Some((target, _)) = snapshot.mapping.first() else {
            return;
        };
        internal.target_node = *target;
        if let Some(ActionData::SetTextSelection(selection)) = &mut internal.data {
            for endpoint in [&mut selection.anchor, &mut selection.focus] {
                let Some((id, _)) = snapshot
                    .mapping
                    .iter()
                    .find(|(_, wire)| *wire == endpoint.node)
                else {
                    return;
                };
                endpoint.node = *id;
            }
        }
        let Some(sequence) = state.next_sequence.checked_add(1).and_then(NonZeroU64::new) else {
            return;
        };
        if queue_len != 0 {
            queue.append(&mut state.queue);
            state.queue = queue;
        }
        state.next_sequence = sequence.get();
        let record = &mut state.records[index];
        record.events += 1;
        let record_id = record.id;
        state.event_bytes += bytes;
        state
            .queue
            .push_back(QueuedAction::Managed(OriginalAccessibilityEvent {
                capture: Arc::new(EventCapture {
                    source: self.clone(),
                    association: association_id,
                    record: record_id,
                    snapshot,
                    root_snapshot,
                    root_record,
                    request,
                    internal_request: internal,
                    sequence,
                    bytes,
                    status: AtomicUsize::new(0),
                }),
            }));
    }
}

pub(super) struct ExportTransaction {
    serial: u64,
    records: Vec<(u64, u64, Option<Arc<ExportSnapshot>>)>,
}

impl WinitActionRequestHandler {
    pub(super) fn prepare_export(
        &mut self,
        mut tree: TreeUpdate,
    ) -> Result<(TreeUpdate, ExportTransaction), AccessibilitySourceError> {
        if self.native_closed || self.invalid {
            return Err(AccessibilitySourceError::Closed);
        }
        if self.export_inflight {
            return Err(AccessibilitySourceError::Busy);
        }
        let serial = self
            .transaction
            .checked_add(1)
            .ok_or(AccessibilitySourceError::Exhausted)?;
        let closing: Vec<NodeId> = self
            .records
            .iter()
            .filter(|record| record.closing)
            .flat_map(|record| record.nodes.iter().copied())
            .collect();
        mapping::withdraw(&mut tree, &closing);
        let present = |entry: &&NodeMapping| {
            entry.record.is_some() || tree.nodes.iter().any(|(id, _)| *id == entry.internal)
        };
        let existing = self.mapping.iter().filter(present).count();
        let missing = tree
            .nodes
            .iter()
            .filter(|(internal, _)| !self.mapping.iter().any(|entry| entry.internal == *internal))
            .count();
        let replace_mapping = existing != self.mapping.len() || missing != 0;
        let mapping_len = if replace_mapping {
            existing
                .checked_add(missing)
                .ok_or(AccessibilitySourceError::Capacity)?
        } else {
            0
        };
        let submitted =
            |record: &ExportRecord| {
                record.committed.as_ref().is_some_and(|snapshot| {
                    snapshot.revision == record.desired_revision
                        && snapshot.mapping.len() == record.nodes.len()
                        && snapshot.mapping.iter().zip(&record.nodes).all(
                            |((internal, wire), node)| {
                                internal == node
                                    && self.mapping.iter().any(|entry| {
                                        entry.internal == *internal
                                            && entry.wire == *wire
                                            && entry.record == Some(record.id)
                                    })
                            },
                        )
                })
            };
        let snapshot_bytes = self
            .records
            .iter()
            .filter(|record| {
                !record.closing
                    && !submitted(record)
                    && record
                        .nodes
                        .iter()
                        .all(|id| tree.nodes.iter().any(|(node, _)| node == id))
            })
            .try_fold(0usize, |bytes, record| {
                bytes
                    .checked_add(size_of::<ExportSnapshot>())?
                    .checked_add(
                        record
                            .nodes
                            .len()
                            .checked_mul(size_of::<(NodeId, NodeId)>())?,
                    )?
                    .checked_add(record.actions.len().checked_mul(size_of::<Action>())?)
            })
            .ok_or(AccessibilitySourceError::Capacity)?;
        let charge = |mapping_capacity: usize, transaction_capacity: usize, snapshots: usize| {
            size_of::<ExportTransaction>()
                .checked_add(transaction_capacity.checked_mul(size_of::<(
                    u64,
                    u64,
                    Option<Arc<ExportSnapshot>>,
                )>())?)?
                .checked_add(snapshots)?
                .checked_add(mapping_capacity.checked_mul(size_of::<NodeMapping>())?)
        };
        self.check_capacity(charge(mapping_len, self.records.len(), snapshot_bytes))?;
        let mut next_mapping = Vec::new();
        if replace_mapping {
            next_mapping
                .try_reserve_exact(mapping_len)
                .map_err(|_| AccessibilitySourceError::Capacity)?;
            next_mapping.extend(self.mapping.iter().filter(present).copied());
            for (internal, _) in &tree.nodes {
                if !next_mapping.iter().any(|entry| entry.internal == *internal) {
                    next_mapping.push(NodeMapping {
                        internal: *internal,
                        wire: wire_id()?,
                        record: None,
                    });
                }
            }
        }
        let mapping = if replace_mapping {
            &next_mapping
        } else {
            &self.mapping
        };
        let mut records = Vec::new();
        records
            .try_reserve_exact(self.records.len())
            .map_err(|_| AccessibilitySourceError::Capacity)?;
        self.check_capacity(charge(
            next_mapping.capacity(),
            records.capacity(),
            snapshot_bytes,
        ))?;
        let mut actual_snapshot_bytes = 0usize;
        for record in &self.records {
            if record.closing {
                records.push((record.id, record.desired_revision, None));
                continue;
            }
            if !record
                .nodes
                .iter()
                .all(|id| tree.nodes.iter().any(|(node, _)| node == id))
            {
                continue;
            }
            let root = &mut tree
                .nodes
                .iter_mut()
                .find(|(id, _)| *id == record.nodes[0])
                .expect("complete original export members checked")
                .1;
            root.clear_actions();
            for action in &record.actions {
                root.add_action(*action);
            }
            // Geometry-only exports reuse their actual submitted input snapshot.
            let snapshot = if submitted(record) {
                Arc::clone(record.committed.as_ref().unwrap())
            } else {
                let mut members = Vec::new();
                members
                    .try_reserve_exact(record.nodes.len())
                    .map_err(|_| AccessibilitySourceError::Capacity)?;
                for internal in &record.nodes {
                    let wire = mapping
                        .iter()
                        .find(|entry| {
                            entry.internal == *internal && entry.record == Some(record.id)
                        })
                        .map(|entry| entry.wire)
                        .ok_or(AccessibilitySourceError::Stale)?;
                    members.push((*internal, wire));
                }
                let mut actions = Vec::new();
                actions
                    .try_reserve_exact(record.actions.len())
                    .map_err(|_| AccessibilitySourceError::Capacity)?;
                actions.extend_from_slice(&record.actions);
                let snapshot = ExportSnapshot {
                    record: record.id,
                    revision: record.desired_revision,
                    mapping: members,
                    payload: Arc::clone(&record.payload),
                    payload_bytes: record.payload_bytes,
                    actions,
                    submitted: AtomicBool::new(false),
                };
                actual_snapshot_bytes = actual_snapshot_bytes
                    .checked_add(
                        snapshot
                            .metadata_bytes()
                            .ok_or(AccessibilitySourceError::Capacity)?,
                    )
                    .ok_or(AccessibilitySourceError::Capacity)?;
                self.check_capacity(charge(
                    next_mapping.capacity(),
                    records.capacity(),
                    actual_snapshot_bytes,
                ))?;
                Arc::new(snapshot)
            };
            records.push((record.id, record.desired_revision, Some(snapshot)));
        }
        mapping::translate_tree(&mut tree, mapping)?;
        let inflight_bytes = charge(0, records.capacity(), actual_snapshot_bytes)
            .ok_or(AccessibilitySourceError::Capacity)?;
        self.check_capacity(charge(
            next_mapping.capacity(),
            records.capacity(),
            actual_snapshot_bytes,
        ))?;
        if replace_mapping {
            self.mapping = next_mapping;
        }
        for record in &mut self.records {
            if record.closing {
                continue;
            }
            record.inflight = records
                .iter()
                .find(|(id, _, _)| *id == record.id)
                .and_then(|(_, _, snapshot)| snapshot.as_ref())
                .map(Arc::clone);
            record.pending = record.inflight.as_ref().is_none_or(|snapshot| {
                record
                    .committed
                    .as_ref()
                    .is_none_or(|old| !Arc::ptr_eq(old, snapshot))
            });
        }
        self.transaction = serial;
        self.export_inflight = true;
        // This is storage still held by this original SDK call outside the mutex,
        // not an export receipt. It stays charged through the actual return.
        self.inflight_bytes = inflight_bytes;
        Ok((tree, ExportTransaction { serial, records }))
    }

    pub(super) fn commit_export(&mut self, transaction: ExportTransaction, invoked: bool) {
        if self.transaction != transaction.serial {
            self.invalid = true;
            return;
        }
        self.active = invoked && !self.native_closed;
        for (id, revision, snapshot) in transaction.records {
            let Some(record) = self.records.iter_mut().find(|record| record.id == id) else {
                self.invalid = true;
                return;
            };
            record.inflight = None;
            if record.desired_revision != revision {
                continue;
            }
            if invoked {
                match snapshot {
                    Some(snapshot) => {
                        // Closing during the SDK call cannot turn an actual
                        // submitted export into a never-submitted reservation.
                        snapshot.submitted.store(true, Ordering::Release);
                        record.committed = Some(snapshot);
                        record.ever_exported = true;
                        record.pending = record.closing;
                    }
                    None if record.closing => {
                        record.withdrawn = true;
                        record.pending = false;
                    }
                    _ => {}
                }
            } else {
                record.pending = false;
                if record.closing && !record.ever_exported {
                    record.withdrawn = true;
                }
            }
        }
        self.export_inflight = false;
        self.inflight_bytes = 0;
    }
}

#[cfg(test)]
#[path = "source_tests.rs"]
mod tests;

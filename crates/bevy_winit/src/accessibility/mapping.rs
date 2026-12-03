//! The fixed AccessKit 0.25.1 ROOT NodeId boundary.
use super::source::{AccessibilitySourceError, NodeMapping};
use accesskit::{Node, NodeId, TreeId, TreeUpdate};

fn references(
    node: &mut Node,
    mut resolve: impl FnMut(NodeId) -> Result<Option<NodeId>, AccessibilitySourceError>,
) -> Result<(), AccessibilitySourceError> {
    // Keep this inventory in step with the pinned AccessKit schema. Every
    // reference is translated at the original exporter; editor IDs stay private.
    let values = node
        .children()
        .iter()
        .copied()
        .map(&mut resolve)
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    if values.is_empty() {
        node.clear_children();
    } else {
        node.set_children(values);
    }
    let values = node
        .controls()
        .iter()
        .copied()
        .map(&mut resolve)
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    if values.is_empty() {
        node.clear_controls();
    } else {
        node.set_controls(values);
    }
    let values = node
        .details()
        .iter()
        .copied()
        .map(&mut resolve)
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    if values.is_empty() {
        node.clear_details();
    } else {
        node.set_details(values);
    }
    let values = node
        .described_by()
        .iter()
        .copied()
        .map(&mut resolve)
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    if values.is_empty() {
        node.clear_described_by();
    } else {
        node.set_described_by(values);
    }
    let values = node
        .flow_to()
        .iter()
        .copied()
        .map(&mut resolve)
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    if values.is_empty() {
        node.clear_flow_to();
    } else {
        node.set_flow_to(values);
    }
    let values = node
        .labelled_by()
        .iter()
        .copied()
        .map(&mut resolve)
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    if values.is_empty() {
        node.clear_labelled_by();
    } else {
        node.set_labelled_by(values);
    }
    let values = node
        .owns()
        .iter()
        .copied()
        .map(&mut resolve)
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    if values.is_empty() {
        node.clear_owns();
    } else {
        node.set_owns(values);
    }
    let values = node
        .radio_group()
        .iter()
        .copied()
        .map(&mut resolve)
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    if values.is_empty() {
        node.clear_radio_group();
    } else {
        node.set_radio_group(values);
    }
    if let Some(value) = node.active_descendant() {
        match resolve(value)? {
            Some(value) => node.set_active_descendant(value),
            None => node.clear_active_descendant(),
        }
    }
    if let Some(value) = node.error_message() {
        match resolve(value)? {
            Some(value) => node.set_error_message(value),
            None => node.clear_error_message(),
        }
    }
    if let Some(value) = node.in_page_link_target() {
        match resolve(value)? {
            Some(value) => node.set_in_page_link_target(value),
            None => node.clear_in_page_link_target(),
        }
    }
    if let Some(value) = node.member_of() {
        match resolve(value)? {
            Some(value) => node.set_member_of(value),
            None => node.clear_member_of(),
        }
    }
    if let Some(value) = node.next_on_line() {
        match resolve(value)? {
            Some(value) => node.set_next_on_line(value),
            None => node.clear_next_on_line(),
        }
    }
    if let Some(value) = node.previous_on_line() {
        match resolve(value)? {
            Some(value) => node.set_previous_on_line(value),
            None => node.clear_previous_on_line(),
        }
    }
    if let Some(value) = node.popup_for() {
        match resolve(value)? {
            Some(value) => node.set_popup_for(value),
            None => node.clear_popup_for(),
        }
    }
    if let Some(mut selection) = node.text_selection().cloned() {
        match (
            resolve(selection.anchor.node)?,
            resolve(selection.focus.node)?,
        ) {
            (Some(anchor), Some(focus)) => {
                selection.anchor.node = anchor;
                selection.focus.node = focus;
                node.set_text_selection(selection);
            }
            _ => node.clear_text_selection(),
        }
    }
    Ok(())
}

pub(super) fn translate_tree(
    tree: &mut TreeUpdate,
    mapping: &[NodeMapping],
) -> Result<(), AccessibilitySourceError> {
    if tree.tree_id != TreeId::ROOT {
        return Err(AccessibilitySourceError::Unsupported);
    }
    let members = tree.nodes.iter().map(|(id, _)| *id).collect::<Vec<_>>();
    if members
        .iter()
        .enumerate()
        .any(|(i, id)| members[..i].contains(id))
    {
        return Err(AccessibilitySourceError::Stale);
    }
    let resolve = |id| {
        if !members.contains(&id) {
            return Err(AccessibilitySourceError::Stale);
        }
        mapping
            .iter()
            .find(|entry| entry.internal == id)
            .map(|entry| entry.wire)
            .ok_or(AccessibilitySourceError::Stale)
    };
    for (id, node) in &mut tree.nodes {
        *id = resolve(*id)?;
        references(node, |id| resolve(id).map(Some))?;
    }
    tree.focus = resolve(tree.focus)?;
    if let Some(info) = &mut tree.tree {
        info.root = resolve(info.root)?;
    }
    Ok(())
}

/// Remove the original exports and all of their actual descendants from the
/// full update, including every surviving incoming reference and focus.
pub(super) fn withdraw(tree: &mut TreeUpdate, roots: &[NodeId]) {
    if roots.is_empty() {
        return;
    }
    let Some(root) = tree
        .tree
        .as_ref()
        .map(|info| info.root)
        .or_else(|| tree.nodes.first().map(|(id, _)| *id))
    else {
        return;
    };
    let mut removed = roots.to_vec();
    loop {
        let before = removed.len();
        for (id, node) in &tree.nodes {
            if removed.contains(id) {
                for child in node.children() {
                    if !removed.contains(child) {
                        removed.push(*child);
                    }
                }
            }
        }
        if removed.len() == before {
            break;
        }
    }
    // A managed control may never own the native ROOT.
    removed.retain(|id| *id != root);
    tree.nodes.retain(|(id, _)| !removed.contains(id));
    for (_, node) in &mut tree.nodes {
        references(node, |id| Ok((!removed.contains(&id)).then_some(id)))
            .expect("withdrawal only removes references");
    }
    if removed.contains(&tree.focus) {
        tree.focus = root;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use accesskit::{Role, TextPosition, TextSelection, TreeInfo};

    fn tree() -> TreeUpdate {
        let mut root = Node::new(Role::Window);
        root.set_children([NodeId(2)]);
        let mut node = Node::new(Role::TextInput);
        node.set_children([NodeId(3)]);
        node.set_controls([NodeId(3)]);
        node.set_details([NodeId(3)]);
        node.set_described_by([NodeId(3)]);
        node.set_flow_to([NodeId(3)]);
        node.set_labelled_by([NodeId(3)]);
        node.set_owns([NodeId(3)]);
        node.set_radio_group([NodeId(3)]);
        node.set_active_descendant(NodeId(3));
        node.set_error_message(NodeId(3));
        node.set_in_page_link_target(NodeId(3));
        node.set_member_of(NodeId(3));
        node.set_next_on_line(NodeId(3));
        node.set_previous_on_line(NodeId(3));
        node.set_popup_for(NodeId(3));
        node.set_text_selection(TextSelection {
            anchor: TextPosition {
                node: NodeId(3),
                character_index: 2,
            },
            focus: TextPosition {
                node: NodeId(3),
                character_index: 7,
            },
        });
        TreeUpdate {
            nodes: vec![
                (NodeId(1), root),
                (NodeId(2), node),
                (NodeId(3), Node::new(Role::TextRun)),
            ],
            tree: Some(TreeInfo::new(NodeId(1))),
            tree_id: TreeId::ROOT,
            focus: NodeId(2),
        }
    }

    #[test]
    fn every_pinned_node_reference_uses_the_same_wire_mapping() {
        let mut tree = tree();
        let mapping = (1..=3)
            .map(|id| NodeMapping {
                internal: NodeId(id),
                wire: NodeId(id + 100),
                record: None,
            })
            .collect::<Vec<_>>();
        translate_tree(&mut tree, &mapping).unwrap();
        assert_eq!(tree.tree.as_ref().unwrap().root, NodeId(101));
        assert_eq!(tree.focus, NodeId(102));
        assert_eq!(
            tree.nodes.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            [NodeId(101), NodeId(102), NodeId(103)]
        );
        let node = &tree.nodes[1].1;
        assert_eq!(node.children(), [NodeId(103)]);
        assert_eq!(node.controls(), [NodeId(103)]);
        assert_eq!(node.details(), [NodeId(103)]);
        assert_eq!(node.described_by(), [NodeId(103)]);
        assert_eq!(node.flow_to(), [NodeId(103)]);
        assert_eq!(node.labelled_by(), [NodeId(103)]);
        assert_eq!(node.owns(), [NodeId(103)]);
        assert_eq!(node.radio_group(), [NodeId(103)]);
        assert_eq!(node.active_descendant(), Some(NodeId(103)));
        assert_eq!(node.error_message(), Some(NodeId(103)));
        assert_eq!(node.in_page_link_target(), Some(NodeId(103)));
        assert_eq!(node.member_of(), Some(NodeId(103)));
        assert_eq!(node.next_on_line(), Some(NodeId(103)));
        assert_eq!(node.previous_on_line(), Some(NodeId(103)));
        assert_eq!(node.popup_for(), Some(NodeId(103)));
        let selection = node.text_selection().unwrap();
        assert_eq!(
            (selection.anchor.node, selection.anchor.character_index),
            (NodeId(103), 2)
        );
        assert_eq!(
            (selection.focus.node, selection.focus.character_index),
            (NodeId(103), 7)
        );
    }

    #[test]
    fn withdrawal_removes_subtree_all_incoming_references_and_focus() {
        let mut tree = tree();
        // Keep the text owner, withdraw its original TextRun export.
        tree.focus = NodeId(3);
        withdraw(&mut tree, &[NodeId(3)]);
        assert_eq!(tree.focus, NodeId(1));
        assert_eq!(tree.nodes.len(), 2);
        let node = &tree.nodes[1].1;
        assert!(node.children().is_empty());
        assert!(node.controls().is_empty());
        assert!(node.details().is_empty());
        assert!(node.described_by().is_empty());
        assert!(node.flow_to().is_empty());
        assert!(node.labelled_by().is_empty());
        assert!(node.owns().is_empty());
        assert!(node.radio_group().is_empty());
        assert!(node.active_descendant().is_none());
        assert!(node.error_message().is_none());
        assert!(node.in_page_link_target().is_none());
        assert!(node.member_of().is_none());
        assert!(node.next_on_line().is_none());
        assert!(node.previous_on_line().is_none());
        assert!(node.popup_for().is_none());
        assert!(node.text_selection().is_none());
        withdraw(&mut tree, &[NodeId(2)]);
        assert_eq!(tree.nodes.len(), 1);
        assert!(tree.nodes[0].1.children().is_empty());
    }

    #[test]
    fn a_mapping_for_an_absent_node_cannot_validate_a_dangling_reference() {
        let mut tree = tree();
        tree.nodes.pop();
        let mapping = (1..=3)
            .map(|id| NodeMapping {
                internal: NodeId(id),
                wire: NodeId(id + 100),
                record: None,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            translate_tree(&mut tree, &mapping),
            Err(AccessibilitySourceError::Stale)
        );
    }
}

use std::collections::VecDeque;
use std::iter::Iterator;

use super::RegressionTreeNode;
use linfa::Float;

/// Level-order (BFT) iterator of nodes in a regression tree
#[derive(Debug, Clone, PartialEq)]
pub struct RegressionNodeIter<'a, F> {
    queue: VecDeque<&'a RegressionTreeNode<F>>,
}

impl<'a, F> RegressionNodeIter<'a, F> {
    pub fn new(queue: VecDeque<&'a RegressionTreeNode<F>>) -> Self {
        RegressionNodeIter { queue }
    }
}

impl<'a, F: Float> Iterator for RegressionNodeIter<'a, F> {
    type Item = &'a RegressionTreeNode<F>;

    fn next(&mut self) -> Option<Self::Item> {
        #[allow(clippy::manual_inspect)]
        self.queue.pop_front().map(|node| {
            node.children()
                .into_iter()
                .filter_map(|x| x.as_ref())
                .for_each(|child| self.queue.push_back(child));
            node
        })
    }
}

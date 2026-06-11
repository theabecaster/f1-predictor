use ratatui::crossterm::event::{self, Event, KeyEvent, KeyEventKind};
use tokio::sync::mpsc::UnboundedSender;

use crate::app::Message;

/// Blocking input reader on a dedicated thread; forwards key presses
/// into the app's message channel.
pub fn spawn_input_thread(tx: UnboundedSender<Message>) {
    std::thread::spawn(move || {
        loop {
            match event::read() {
                Ok(Event::Key(key @ KeyEvent { kind: KeyEventKind::Press, .. })) => {
                    if tx.send(Message::Key(key)).is_err() {
                        return;
                    }
                }
                Ok(Event::Resize(..)) => {
                    if tx.send(Message::Redraw).is_err() {
                        return;
                    }
                }
                Ok(_) => {}
                Err(_) => return,
            }
        }
    });
}

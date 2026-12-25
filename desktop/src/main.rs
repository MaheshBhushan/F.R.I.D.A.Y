//! FRIDAY desktop: a GPUI control panel for the voice assistant.
//!
//! It talks only to the daemon's WebSocket gateway (`friday.gateway`), so it
//! needs a running FRIDAY and its gateway token, and nothing else.

mod app;
mod gateway;
mod model;
mod protocol;

use gpui_kit::component::{Theme, ThemeMode};
use gpui_kit::*;

fn main() {
    gpui_kit::application()
        .with_assets(gpui_kit::assets::Assets)
        .run(|cx| {
            gpui_kit::init(cx);
            Theme::change(ThemeMode::Dark, None, cx);
            app::bind_keys(cx);
            // GPUI leaves quitting to the application; a panel with no window has no purpose.
            cx.on_window_closed(|cx, _| {
                if cx.windows().is_empty() {
                    cx.quit();
                }
            })
            .detach();

            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(Bounds::centered(
                    None,
                    size(px(1000.), px(680.)),
                    cx,
                ))),
                titlebar: Some(TitlebarOptions {
                    title: Some("FRIDAY".into()),
                    ..Default::default()
                }),
                app_id: Some("friday-desktop".into()),
                ..Default::default()
            };
            gpui_kit::open_window(options, cx, |window, cx| {
                cx.new(|cx| app::FridayApp::new(window, cx))
            })
            .expect("failed to open the FRIDAY window");
            cx.activate(true);
        });
}
